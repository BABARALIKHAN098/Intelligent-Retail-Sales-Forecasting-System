"""Smoke test or roll out the API on a single Linux Docker host."""

import argparse
import json
import math
import os
import secrets
import re
import subprocess
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen
from uuid import uuid4

PROBE = secrets.token_urlsafe(32)
SERVICE = "retail-forecast-api"
OWNER = "retail.forecast.managed"


def docker(*args):
    result = subprocess.run(["docker", *args], check=True, text=True, stdout=subprocess.PIPE,
                            env={**os.environ, "RETAIL_PROBE": PROBE})
    return result.stdout.strip()


def probe(url, store, item, production):
    """Require a usable forecast, including the intended evaluation decision."""
    deadline = time.monotonic() + 180
    while True:
        try:
            with urlopen(Request(url + "/health", headers={"X-Probe": PROBE}), timeout=5) as response:
                health = json.load(response)
            break
        except (URLError, TimeoutError, ConnectionError) as exc:
            if time.monotonic() >= deadline:
                raise RuntimeError("API did not become ready") from exc
            time.sleep(2)
    expected = ("full", "accepted") if production else ("sample", "diagnostic_only")
    if (health.get("status") != "ready" or health.get("horizon") != 28
            or (health.get("scope"), health.get("decision")) != expected):
        raise RuntimeError("Unexpected model scope or acceptance decision")
    body = json.dumps({"store_id": store, "item_id": item}).encode()
    request = Request(url + "/predict", data=body, headers={"X-Probe": PROBE, "Content-Type": "application/json"})
    with urlopen(request, timeout=30) as response:
        result = json.load(response)
    rows = result["predictions"]
    if (result["trainer_run_id"] != health["trainer_run_id"]
            or result["store_id"] != store or result["item_id"] != item
            or len(rows) != 28 or len({row["date"] for row in rows}) != 28
            or any(not math.isfinite(row["predicted_sales"]) or row["predicted_sales"] < 0
                   for row in rows)):
        raise RuntimeError("Invalid 28-day forecast")
    print("Verified 28 predictions for", health["decision"], health["trainer_run_id"])


def start(name, image, artifacts, config=None, live=False):
    args = [
        "run", "--detach", "--name", name, "--label", OWNER + "=true",
        "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
        "--publish", "127.0.0.1:8000:8000" if live else "127.0.0.1::8000",
    ]
    for directory in ("model_trainer", "model_evaluation", "data_feature_engineering"):
        source = artifacts / directory
        if not source.is_dir() or source.is_symlink() or "," in str(source):
            raise ValueError(f"Invalid artifact directory: {directory}")
        args.extend(["--mount", f"type=bind,src={source},dst=/app/artifacts/{directory},readonly"])
    if not config:
        args.extend(["--env-file", "/etc/retailiq/production.env", "--env", "RETAIL_PRODUCTION=1"])
    args.extend(["--env", "RETAIL_PROBE"])
    if config:
        args.extend(["--mount", f"type=bind,src={config},dst=/app/config/config.yaml,readonly"])
    if live:
        args.extend(["--restart", "unless-stopped"])
    docker(*args, image)


def preflight(image, artifacts, store, item, config=None):
    name = SERVICE + "-check-" + uuid4().hex
    start(name, image, artifacts, config)
    try:
        address = docker("port", name, "8000/tcp")
        if not re.fullmatch(r"127\.0\.0\.1:[0-9]+", address):
            raise RuntimeError("Unexpected Docker port binding")
        probe("http://" + address, store, item, production=config is None)
    finally:
        docker("rm", "--force", name)


def deploy(image, artifacts, store, item):
    if not re.fullmatch(r"ghcr\.io/[a-z0-9._/-]+@sha256:[a-f0-9]{64}", image):
        raise ValueError("Deployment requires the published GHCR digest")
    docker("pull", image)
    preflight(image, artifacts, store, item)
    # Only replace a container owned by this workflow. Keep it for rollback
    # until the replacement passes its check on the fixed loopback port.
    previous = docker("ps", "-aq", "--filter", f"name=^/{SERVICE}$")
    if previous:
        managed = docker("inspect", "-f", '{{index .Config.Labels "' + OWNER + '"}}', previous)
        if managed != "true":
            raise RuntimeError("Existing container is not managed by this workflow")
    new = SERVICE + "-release-" + uuid4().hex
    if previous:
        docker("stop", previous)
    try:
        start(new, image, artifacts, live=True)
        probe("http://127.0.0.1:8000", store, item, production=True)
        if previous:
            docker("rename", previous, SERVICE + "-old-" + previous)
        docker("rename", new, SERVICE)
    except BaseException:
        try:
            docker("rm", "--force", new)
        finally:
            if previous:
                if docker("inspect", "-f", "{{.Name}}", previous) != "/" + SERVICE:
                    docker("rename", previous, SERVICE)
                docker("start", previous)
        raise
    if previous:
        docker("rm", previous)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "deploy"))
    parser.add_argument("image")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--store")
    parser.add_argument("--item")
    args = parser.parse_args()
    if not args.directory.is_absolute() or not args.directory.is_dir():
        parser.error("An existing absolute path is required")
    if args.mode == "smoke":
        preflight(args.image, args.directory / "artifacts", "A", "x", args.directory / "config.yaml")
    else:
        if not args.store or not args.item:
            parser.error("Configure a valid store and item for the production probe")
        deploy(args.image, args.directory, args.store, args.item)


if __name__ == "__main__":
    main()
