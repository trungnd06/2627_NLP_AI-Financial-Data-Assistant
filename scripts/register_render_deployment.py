"""Record an existing, healthy Render deployment in GitHub's Deployments list.

The supplied SHA must be copied from the Live deploy in Render. The web API does
not expose its source SHA, so HTTP health checks alone cannot identify a commit.
This script never triggers a Render deploy and never calls Gemini.
"""

import json
import os
import re
import time
import urllib.error
import urllib.request

LIVE_URL = "https://ai-financial-assistant-us.onrender.com"
ENVIRONMENT = "production-us"


def request_json(url, *, method="GET", token=None, payload=None):
    headers = {"User-Agent": "financial-assistant-deployment", "Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    body = None
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    with urllib.request.urlopen(request, timeout=30) as response:
        if response.status != 200 and response.status != 201:
            raise ValueError(f"Unexpected HTTP status: {response.status}")
        return json.load(response)


def check_live(*, fetch=request_json, sleep=time.sleep):
    """Allow a free Render instance time to wake, without using an LLM key."""
    for attempt in range(4):
        try:
            meta = fetch(LIVE_URL + "/api/meta")
            if meta.get("versions", {}).get("features") != "features_519_v2":
                raise ValueError("Live service has an unexpected feature version.")
            if not meta.get("latest_period"):
                raise ValueError("Live service did not report a data period.")
            return meta
        except (urllib.error.URLError, TimeoutError, ValueError):
            if attempt == 3:
                raise
            sleep(10)


def register(sha, repository, token, log_url, *, fetch=request_json, health=check_live):
    sha = sha.strip().lower()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError("Copy the full 40-character SHA from the Live Render deployment.")
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
        raise ValueError("GITHUB_REPOSITORY must be owner/repository.")
    if not token:
        raise ValueError("Run this script with the workflow's automatic GITHUB_TOKEN.")
    base = f"https://api.github.com/repos/{repository}"
    commit = fetch(f"{base}/commits/{sha}", token=token)
    if commit.get("sha", "").lower() != sha:
        raise ValueError("GitHub did not resolve the requested deployed commit.")
    health()  # No success record is created if the public service is unhealthy.
    deployment = fetch(f"{base}/deployments", method="POST", token=token, payload={
        "ref": sha, "auto_merge": False, "required_contexts": [],
        "environment": ENVIRONMENT, "production_environment": True,
        "description": "Existing Render Oregon deployment; live SHA supplied by owner and HTTP health verified.",
    })
    deployment_id = int(deployment["id"])
    fetch(f"{base}/deployments/{deployment_id}/statuses", method="POST", token=token, payload={
        "state": "success", "environment": ENVIRONMENT,
        "environment_url": LIVE_URL + "/", "log_url": log_url,
        "description": "Existing Render US service passed /api/meta health check.",
        "auto_inactive": True,
    })
    return deployment_id


def main():
    repository = os.environ.get("GITHUB_REPOSITORY", "")
    run_url = f"https://github.com/{repository}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"
    try:
        deployment_id = register(os.environ.get("DEPLOYED_SHA", ""), repository,
                                 os.environ.get("GITHUB_TOKEN", ""), run_url)
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"HTTP {exc.code}: check live health and GitHub deployments:write permission.") from None
    except (ValueError, urllib.error.URLError, TimeoutError) as exc:
        raise SystemExit(f"Deployment registration failed: {exc}") from None
    summary = (f"## Render US deployment registered\n\n"
               f"- Website: {LIVE_URL}/\n- Environment: `{ENVIRONMENT}`\n"
               f"- Live SHA supplied from Render: `{os.environ['DEPLOYED_SHA'].strip()}`\n"
               f"- GitHub deployment ID: `{deployment_id}`\n\n"
               "The existing service passed an HTTP health check. This workflow did not deploy new code.\n")
    print(summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as output:
            output.write(summary)


if __name__ == "__main__":
    main()
