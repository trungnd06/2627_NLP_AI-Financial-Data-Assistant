"""Seed helpers and explicit, non-overwriting environment manifests."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
from uuid import uuid4

from .paths import project_path


def set_seed(seed: int) -> dict:
    """Seed Python/NumPy only; this does not promise deterministic LLM output."""
    import numpy as np

    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32).")
    random.seed(seed)
    np.random.seed(seed)
    return {"seed": seed, "seeded": ["random", "numpy"], "llm_determinism": "not_verified"}


def config_fingerprint(config: dict) -> str:
    encoded = json.dumps(config, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def new_run_id() -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"setup-{timestamp}-{uuid4().hex[:8]}"


def write_environment_manifest(root: Path, run_id: str, payload: dict) -> Path:
    """Write one run once; preserve an existing run instead of overwriting it."""
    if not re.fullmatch(r"setup-[A-Za-z0-9_-]+", run_id):
        raise ValueError("Invalid setup run ID.")
    destination = project_path(root, f"artifacts/manifests/{run_id}/environment.json")
    # Serialize before creating anything; reject NaN and unsupported objects.
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x", encoding="utf-8") as stream:
        stream.write(text)
    return destination
