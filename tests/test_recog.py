import json

import pytest

torch = pytest.importorskip("torch")

from PIL import Image, ImageDraw

from htr.data.manifest import write_manifest
from htr.data.prepare import export_split
from htr.eval.run import evaluate
from htr.recog.charset import Charset
from htr.recog.data import LineDataset, WidthBucketSampler, collate
from htr.recog.model import CRNN


def test_charset_nfc_and_roundtrip():
    cs = Charset.from_texts(["ड़"])  # precomposed ड़ -> NFC splits into ड + nukta
    assert cs.chars == ["ड", "़"]
    assert cs.encode("ड़") == cs.encode("ड़") == [1, 2]
    assert len(cs) == 3  # two chars + blank


def test_greedy_decode_collapses_repeats_and_blanks():
    cs = Charset(["a", "b"])
    assert cs.decode_greedy([1, 1, 0, 1, 2, 2, 0]) == "aab"


def test_model_output_shape():
    model = CRNN(n_classes=10)
    out = model(torch.zeros(2, 1, 64, 200))
    assert out.shape == (50, 2, 10)
    assert CRNN.output_lengths(torch.tensor([200, 7])).tolist() == [50, 1]


def test_height_must_be_multiple_of_32():
    with pytest.raises(ValueError):
        CRNN(10, height=48)


def test_bucket_sampler_covers_every_index_once():
    batches = list(WidthBucketSampler([5, 1, 9, 3, 7, 2, 8], batch_size=3, shuffle=True, seed=1))
    assert sorted(i for b in batches for i in b) == list(range(7))


def _text_image(text):
    im = Image.new("RGB", (12 + 7 * len(text), 24), "white")
    ImageDraw.Draw(im).text((4, 6), text, fill="black")
    return {"image": im, "text": text}


@pytest.fixture
def tiny_dataset(tmp_path):
    words = {
        "train": ["cab", "bad", "dab", "add"] * 4,
        "val": ["cab", "bad"],
        "test": ["dab", "add"],
    }
    for split, ws in words.items():
        write_manifest(
            tmp_path / f"{split}.jsonl",
            export_split(
                [_text_image(w) for w in ws], tmp_path, "tiny", split, "latin", "synthetic"
            ),
        )
    return tmp_path


def test_collate_pads_to_widest(tiny_dataset):
    cs = Charset.from_texts(["abcd"])
    ds = LineDataset(tiny_dataset / "train.jsonl", cs, height=32)
    x, widths, targets, tlens, ids = collate([ds[0], ds[1]])
    assert x.shape[:3] == (2, 1, 32) and x.shape[3] == int(widths.max())
    assert targets.numel() == int(tlens.sum()) and len(ids) == 2


def test_model_can_overfit_a_tiny_batch(tiny_dataset):
    torch.manual_seed(0)
    cs = Charset.from_texts(["abcd"])
    ds = LineDataset(tiny_dataset / "train.jsonl", cs, height=32)
    x, widths, targets, tlens, _ = collate([ds[i] for i in range(4)])
    model = CRNN(len(cs), height=32, hidden=64)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    ctc = torch.nn.CTCLoss(zero_infinity=True)
    losses = []
    for _ in range(60):
        lp = model(x).log_softmax(2)
        loss = ctc(lp, targets, CRNN.output_lengths(widths), tlens)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]


def test_train_predict_score_end_to_end(tiny_dataset, tmp_path):
    from htr.recog import predict, train

    runs = tmp_path / "runs"
    train.main(
        [
            "--data",
            str(tiny_dataset),
            "--name",
            "t",
            "--out",
            str(runs),
            "--epochs",
            "2",
            "--batch-size",
            "4",
            "--height",
            "32",
            "--hidden",
            "32",
            "--workers",
            "0",
            "--device",
            "cpu",
        ]
    )
    run = runs / "t"
    assert (run / "best.pt").exists() and len((run / "metrics.jsonl").read_text().splitlines()) == 2

    preds = predict.predict(
        str(run / "best.pt"), str(tiny_dataset / "test.jsonl"), device_name="cpu", workers=0
    )
    assert {p["id"] for p in preds} == {"tiny-test-000000", "tiny-test-000001"}
    assert all(0.0 <= p["confidence"] <= 1.0 and p["seconds"] >= 0 for p in preds)

    pfile = tmp_path / "preds.jsonl"
    pfile.write_text("".join(json.dumps(p) + "\n" for p in preds))
    r = evaluate(tiny_dataset / "test.jsonl", pfile)
    assert r["missing_predictions"] == 0 and r["cer"] >= 0.0

    # resume continues from the saved epoch instead of restarting
    train.main(
        [
            "--data",
            str(tiny_dataset),
            "--name",
            "t",
            "--out",
            str(runs),
            "--epochs",
            "3",
            "--batch-size",
            "4",
            "--height",
            "32",
            "--hidden",
            "32",
            "--workers",
            "0",
            "--device",
            "cpu",
            "--resume",
        ]
    )
    assert len((run / "metrics.jsonl").read_text().splitlines()) == 3
