"""GitHub deployment records must describe a real healthy service and explicit SHA."""

import importlib.util
from pathlib import Path
import urllib.error

import pytest

_spec = importlib.util.spec_from_file_location(
    "register_render", Path(__file__).resolve().parents[2] / "scripts/register_render_deployment.py"
)
module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(module)
SHA = "a" * 40


def test_register_records_explicit_live_sha_and_us_url():
    calls = []

    def fetch(url, **kwargs):
        calls.append((url, kwargs))
        return {"sha": SHA} if "/commits/" in url else {"id": 123}

    result = module.register(SHA, "owner/repo", "fake-token", "https://github.com/log", fetch=fetch,
                             health=lambda: calls.append(("health", {})))
    assert result == 123
    assert calls[1][0] == "health"
    assert calls[2][1]["payload"]["ref"] == SHA
    assert calls[2][1]["payload"]["auto_merge"] is False
    status = calls[3][1]["payload"]
    assert status["state"] == "success"
    assert status["environment"] == "production-us"
    assert status["environment_url"] == module.LIVE_URL + "/"


@pytest.mark.parametrize("sha", ["main", "890cb18", "$(unsafe)", "z" * 40])
def test_bad_sha_is_rejected_without_network(sha):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid SHA must not make network requests")

    with pytest.raises(ValueError, match="40-character"):
        module.register(sha, "owner/repo", "fake", "log", fetch=unexpected)


def test_unhealthy_site_creates_no_deployment():
    calls = []

    def fetch(url, **kwargs):
        calls.append(url)
        return {"sha": SHA}

    def health():
        raise ValueError("Site unavailable")

    with pytest.raises(ValueError, match="Site unavailable"):
        module.register(SHA, "owner/repo", "fake", "log", fetch=fetch, health=health)
    assert calls == [f"https://api.github.com/repos/owner/repo/commits/{SHA}"]


def test_unknown_commit_creates_no_deployment():
    with pytest.raises(ValueError, match="resolve"):
        module.register(SHA, "owner/repo", "fake", "log", fetch=lambda *a, **kw: {"sha": "b" * 40})


def test_health_retries_cold_start_without_sending_github_token():
    calls, sleeps = [], []

    def fetch(url):
        calls.append(url)
        if len(calls) == 1:
            raise urllib.error.URLError("Cold start")
        return {"versions": {"features": "features_519_v2"}, "latest_period": "2025Q4"}

    result = module.check_live(fetch=fetch, sleep=sleeps.append)
    assert result["latest_period"] == "2025Q4"
    assert calls == [module.LIVE_URL + "/api/meta"] * 2
    assert sleeps == [10]


def test_wrong_application_fails_health_verification():
    with pytest.raises(ValueError, match="unexpected feature version"):
        module.check_live(fetch=lambda url: {"versions": {"features": "another-app"}}, sleep=lambda _: None)
