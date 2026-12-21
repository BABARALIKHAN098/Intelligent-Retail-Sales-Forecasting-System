"""Exercise the production gates and Docker recovery sequence without a daemon."""

import json
from io import BytesIO
from unittest.mock import call, patch

import pytest

from scripts import rollout


IMAGE = "ghcr.io/example/forecast@sha256:" + "a" * 64


def response(**kwargs):
    return BytesIO(json.dumps(kwargs).encode())


def health(scope="full", decision="accepted"):
    return response(scope=scope, decision=decision, horizon=28, status="ready", trainer_run_id="fit")


def forecast(length=28):
    rows = [dict(date=f"2016-04-{i+1:02}", predicted_sales=1.25) for i in range(length)]
    return response(store_id="S", item_id="A", predictions=rows, trainer_run_id="fit")


@pytest.mark.parametrize("scope,decision", [("sample", "diagnostic_only"), ("full", "rejected")])
def test_production_refuses_unaccepted_model(scope, decision):
    with patch.object(rollout, "urlopen", return_value=health(scope, decision)) as request:
        with pytest.raises(RuntimeError, match="decision"):
            rollout.probe("http://localhost", "S", "A", production=True)
        request.assert_called_once()


def test_smoke_requires_a_real_complete_prediction():
    with patch.object(rollout, "urlopen", side_effect=[
        health("sample", "diagnostic_only"), forecast(), health(), forecast(27)
    ]):
        rollout.probe("http://localhost", "S", "A", production=False)
        with pytest.raises(RuntimeError, match="28-day"):
            rollout.probe("http://localhost", "S", "A", production=True)


def test_preflight_failure_never_stops_live_service(tmp_path):
    with (patch.object(rollout, "docker", return_value="127.0.0.1:41234") as docker,
          patch.object(rollout, "start") as start,
          patch.object(rollout, "probe", side_effect=RuntimeError("unhealthy"))):
        with pytest.raises(RuntimeError, match="unhealthy"):
            rollout.deploy(IMAGE, tmp_path, "S", "A")
        name = start.call_args.args[0]
        assert docker.call_args_list == [
            call("pull", IMAGE), call("port", name, "8000/tcp"), call("rm", "--force", name)
        ]


def test_cutover_failure_restores_old_container(tmp_path):
    with (patch.object(rollout, "preflight"),
          patch.object(rollout, "docker", side_effect=[
              "", "old", "true", "", "", "/" + rollout.SERVICE, ""
          ]) as docker,
          patch.object(rollout, "start") as start,
          patch.object(rollout, "probe", side_effect=RuntimeError("unhealthy"))):
        with pytest.raises(RuntimeError, match="unhealthy"):
            rollout.deploy(IMAGE, tmp_path, "S", "A")
        name = start.call_args.args[0]
        assert call("stop", "old") in docker.call_args_list
        assert call("rm", "--force", name) in docker.call_args_list
        assert docker.call_args == call("start", "old")
        assert call("rm", "old") not in docker.call_args_list


def test_live_mounts_and_port_are_restricted(tmp_path):
    for name in ("model_trainer", "model_evaluation", "data_feature_engineering"):
        (tmp_path / name).mkdir()
    with patch.object(rollout, "docker") as docker:
        rollout.start("name", IMAGE, tmp_path, live=True)
        args = docker.call_args.args
        mounts = [arg for arg in args if arg.startswith("type=bind")]
        assert len(mounts) == 3 and all(m.endswith(",readonly") for m in mounts)
        assert "--read-only" in args and "127.0.0.1:8000:8000" in args
        assert args[-1] == IMAGE
        with pytest.raises(ValueError, match="digest"):
            rollout.deploy("ghcr.io/example/forecast:latest", tmp_path, "S", "A")
        docker.assert_called_once()
