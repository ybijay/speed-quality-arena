"""Models in the same group share one GPU: a race can have at most one of them."""

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from arena.cli import app as cli
from arena.config import ModelSpec, group_conflict, load_config
from arena.server import create_app
from test_server import events

QWEN4 = "Qwen4 35B-A3B (Blueboy, Strata)"
QWEN36 = "Qwen3.6 35B-A3B (Blueboy, Ollama)"


def test_group_conflict():
    a, b = ModelSpec("A", "x", "a", group="gpu"), ModelSpec("B", "x", "b", group="gpu")
    c, d = ModelSpec("C", "x", "c"), ModelSpec("D", "x", "d")
    assert group_conflict([a, c, d]) is None and group_conflict([b, c, d]) is None
    assert "A and B" in group_conflict([a, c, b])


def test_the_two_qwens_share_a_group():
    groups = {m.label: m.group for m in load_config().models}
    assert groups[QWEN4] and groups[QWEN4] == groups[QWEN36]
    assert group_conflict([m for m in load_config().models if m.enabled]) is None


def test_server_refuses_both():
    client = TestClient(create_app())
    models = {m["label"]: m for m in client.get("/api/models").json()}
    assert models[QWEN4]["group"] == models[QWEN36]["group"] and models["GLM 5.3 Flash"]["group"] is None
    for url, extra in (("/api/race", {"task": "summarizing"}), ("/api/suite", {})):
        got = events(client.get(url, params={**extra, "models": [QWEN4, QWEN36]}).text)
        assert [kind for kind, _ in got] == ["failed"]
        assert "same GPU" in got[0][1]["error"]


def test_cli_refuses_both():
    result = CliRunner().invoke(cli, ["race", "summarizing", "-m", QWEN4, "-m", QWEN36])
    assert result.exit_code == 2 and "same GPU" in result.output
