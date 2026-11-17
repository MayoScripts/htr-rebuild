import json

import pytest

from htr.baselines.trivial import predict
from htr.data.manifest import Sample, write_manifest
from htr.eval.run import evaluate, main


@pytest.fixture
def manifest(tmp_path):
    path = tmp_path / "test.jsonl"
    write_manifest(
        path,
        [
            Sample("s1", "i1.png", "the cat", "test", "latin"),
            Sample("s2", "i2.png", "a dog", "test", "latin"),
        ],
    )
    return path


def _write_preds(path, preds):
    path.write_text("".join(json.dumps(p) + "\n" for p in preds), encoding="utf-8")
    return path


def test_oracle_scores_zero(manifest, tmp_path):
    preds = _write_preds(tmp_path / "p.jsonl", predict("oracle", str(manifest)))
    r = evaluate(manifest, preds)
    assert r["cer"] == 0.0 and r["exact_match"] == 1.0 and r["missing_predictions"] == 0


def test_empty_scores_one(manifest, tmp_path):
    preds = _write_preds(tmp_path / "p.jsonl", predict("empty", str(manifest)))
    assert evaluate(manifest, preds)["cer"] == 1.0


def test_missing_predictions_count_as_misses(manifest, tmp_path):
    preds = _write_preds(tmp_path / "p.jsonl", [{"id": "s1", "text": "the cat"}])
    r = evaluate(manifest, preds)
    assert r["missing_predictions"] == 1
    assert r["cer"] == pytest.approx(5 / 12)  # "a dog" fully missed: 5 of 12 ref chars


def test_unknown_ids_rejected(manifest, tmp_path):
    preds = _write_preds(tmp_path / "p.jsonl", [{"id": "nope", "text": "x"}])
    with pytest.raises(ValueError, match="not in the manifest"):
        evaluate(manifest, preds)


def test_seconds_are_averaged(manifest, tmp_path):
    preds = _write_preds(
        tmp_path / "p.jsonl",
        [
            {"id": "s1", "text": "the cat", "seconds": 0.2},
            {"id": "s2", "text": "a dog", "seconds": 0.4},
        ],
    )
    assert evaluate(manifest, preds)["seconds_per_sample"] == pytest.approx(0.3)


def test_mode_baseline_skips_whitespace(manifest, tmp_path):
    preds = predict("mode", str(manifest), train=str(manifest))
    assert all(p["text"] and not p["text"].isspace() for p in preds)


def test_cli_writes_json(manifest, tmp_path, capsys):
    preds = _write_preds(tmp_path / "p.jsonl", predict("oracle", str(manifest)))
    out = tmp_path / "r.json"
    main(
        [
            "--manifest",
            str(manifest),
            "--predictions",
            str(preds),
            "--label",
            "oracle",
            "--out",
            str(out),
        ]
    )
    assert json.loads(out.read_text(encoding="utf-8"))["cer"] == 0.0
    assert "| oracle |" in capsys.readouterr().out
