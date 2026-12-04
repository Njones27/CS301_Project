"""Exercise demo argument handling and output without downloading the encoder."""
import json
import sys

import pytest

import demo


@pytest.mark.parametrize("as_json", [False, True])
def test_demo_cli_routes_custom_messages(tmp_path, monkeypatch, capsys, as_json):
    (tmp_path / "selection.json").write_text("{}")
    monkeypatch.setattr(demo, "RESULTS_DIR", tmp_path)
    calls = []

    def route(messages, **kwargs):
        calls.append((messages, kwargs))
        return [{"message": messages[0], "prediction": "card_arrival",
                 "method": "embedding_logreg", "neighbors_explain_vote": False,
                 "neighbors": [{"cosine_similarity": 0.75, "label": "card_arrival",
                                "text": "Where is my card?"}]}]

    monkeypatch.setattr(demo, "demo_routes", route)
    argv = ["demo.py", "--condition", "full", "--seed", "2", "--neighbors", "1", "Card late"]
    monkeypatch.setattr(sys, "argv", argv + (["--json"] if as_json else []))
    demo.main()
    assert calls == [(["Card late"], {"condition": "full", "seed": 2, "n_neighbors": 1})]
    output = capsys.readouterr().out
    if as_json:
        assert json.loads(output)[0]["prediction"] == "card_arrival"
    else:
        assert "Intent:  card_arrival (embedding_logreg)" in output
        assert "0.750  card_arrival: Where is my card?" in output
        assert "logistic regression makes the prediction" in output


def test_demo_cli_uses_default_messages(tmp_path, monkeypatch):
    (tmp_path / "selection.json").write_text("{}")
    monkeypatch.setattr(demo, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["demo.py"])
    calls = []
    monkeypatch.setattr(demo, "demo_routes", lambda messages, **kwargs: calls.append(messages) or [])
    demo.main()
    assert calls == [demo.DEMO_MESSAGES]


@pytest.mark.parametrize("args", [["--neighbors", "0"], ["--neighbors", "771"], ["--seed", "5"]])
def test_demo_cli_rejects_invalid_arguments(monkeypatch, args):
    monkeypatch.setattr(sys, "argv", ["demo.py", *args])
    with pytest.raises(SystemExit) as error:
        demo.main()
    assert error.value.code == 2


def test_demo_cli_requires_saved_selection(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(demo, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["demo.py"])
    with pytest.raises(SystemExit) as error:
        demo.main()
    assert error.value.code == 2
    assert "Run python -m routing.phase3 first" in capsys.readouterr().err
