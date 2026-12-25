import json

from cnnClassifier.monitoring.promotion import main, should_promote


def test_first_model_is_always_promoted():
    assert should_promote(0.5, None)


def test_better_or_similar_model_is_promoted():
    assert should_promote(0.91, 0.90)
    assert should_promote(0.895, 0.90, tolerance=0.01)


def test_clearly_worse_model_is_rejected():
    assert not should_promote(0.80, 0.90)


def test_cli_prints_promote_flag(tmp_path, capsys):
    candidate = tmp_path / "scores.json"
    current = tmp_path / "current.json"
    candidate.write_text(json.dumps({"loss": 0.3, "accuracy": 0.92}))
    current.write_text(json.dumps({"loss": 0.4, "accuracy": 0.90}))

    assert main(["--candidate", str(candidate), "--current", str(current)]) == 0
    assert capsys.readouterr().out.strip() == "promote=true"

    assert main(["--candidate", str(candidate), "--current", str(tmp_path / "missing.json")]) == 0
    assert capsys.readouterr().out.strip() == "promote=true"

    candidate.write_text(json.dumps({"loss": 0.9, "accuracy": 0.70}))
    main(["--candidate", str(candidate), "--current", str(current)])
    assert capsys.readouterr().out.strip() == "promote=false"
