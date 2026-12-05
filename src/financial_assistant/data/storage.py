"""Immutable HTTP snapshots with checksums, bounded retries and offline replay."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import requests


class SourceError(RuntimeError):
    """A source request, schema or snapshot could not be verified."""


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SnapshotClient:
    def __init__(
        self, raw_root: Path, *, allow_network: bool, timeout: int = 25,
        max_attempts: int = 2, interval: float = 0.5, session=None, expected_checksums=None,
    ):
        self.raw_root = Path(raw_root).resolve()
        self.allow_network = allow_network
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.interval = interval
        self.session = session
        self.expected_checksums = expected_checksums or {}
        self.network_requests = 0
        self._last_request = None

    def _target(self, relative: str) -> Path:
        path = (self.raw_root / relative).resolve()
        if not path.is_relative_to(self.raw_root):
            raise SourceError("Snapshot path escapes its root.")
        return path

    def get(self, relative: str, url: str, *, params=None, kind="json") -> tuple[object, dict]:
        request_url = requests.Request("GET", url, params=params).prepare().url
        target = self._target(relative)
        sidecar = target.with_name(target.name + ".meta.json")
        if target.exists() or sidecar.exists():
            if not target.is_file() or not sidecar.is_file():
                raise SourceError("Incomplete snapshot; use a new dataset_version after inspection.")
            body = target.read_bytes()
            record = json.loads(sidecar.read_text(encoding="utf-8"))
            if (
                record["request_url"] != request_url or record["sha256"] != sha256(body)
                or self.expected_checksums.get(relative, sha256(body)) != sha256(body)
            ):
                raise SourceError("Snapshot URL/checksum mismatch; original data was not overwritten.")
            return self._decode(body, kind), {**record, "cache_hit": True}
        if not self.allow_network:
            raise SourceError("Snapshot missing in offline mode; collect this dataset_version first.")
        if self.session is None:
            self.session = requests.Session()
        response = None
        for attempt in range(self.max_attempts):
            if self._last_request is not None:
                time.sleep(max(0, self.interval - (time.monotonic() - self._last_request)))
            try:
                self.network_requests += 1
                self._last_request = time.monotonic()
                response = self.session.get(request_url, timeout=self.timeout)
            except requests.RequestException:
                if attempt + 1 == self.max_attempts:
                    # Do not serialize exceptions that may contain proxy credentials.
                    raise SourceError("Network request failed; check connectivity or replay a snapshot.") from None
                continue
            if response.status_code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_attempts:
                time.sleep(min(3, attempt + 1))
                continue
            if response.status_code != 200:
                raise SourceError(f"Source returned HTTP {response.status_code}.")
            break
        body = response.content
        if not body or len(body) > 15_000_000:
            raise SourceError("Empty or oversized source response.")
        decoded = self._decode(body, kind)
        expected = self.expected_checksums.get(relative)
        if expected is not None and sha256(body) != expected:
            raise SourceError(
                "Provider content differs from the recorded snapshot. "
                "Obtain the original snapshot or use a new dataset_version."
            )
        record = {
            "request_url": request_url, "final_url": response.url,
            "collected_at": utc_now(), "http_status": response.status_code,
            "content_type": response.headers.get("Content-Type", ""),
            "sha256": sha256(body), "byte_count": len(body), "raw_file": relative,
        }
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(body)
        with sidecar.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2)
        return decoded, {**record, "cache_hit": False}

    @staticmethod
    def _decode(body: bytes, kind: str):
        if kind == "json":
            try:
                value = json.loads(body)
            except (ValueError, UnicodeError):
                raise SourceError("Source returned invalid JSON.") from None
            if not isinstance(value, dict):
                raise SourceError("Source JSON must be an object.")
            if value.get("isSuccess") is False or value.get("Success") is False:
                raise SourceError("Provider reported an unsuccessful request.")
            return value
        if kind == "pdf" and not body.startswith(b"%PDF-"):
            raise SourceError("Expected an issuer PDF, received a different document.")
        return body
