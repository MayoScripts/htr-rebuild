import json
import os
import pickle
import subprocess
import sys

import pytest

torch = pytest.importorskip("torch")

from PIL import Image, ImageDraw

from htr.data.manifest import write_manifest
from htr.data.prepare import export_split
from htr.eval.run import evaluate
from htr.recog.charset import Charset
from htr.recog.data import LineDataset, WidthBucketSampler, augment, collate, load_image
from htr.recog.model import CRNN


def test_charset_nfc_and_roundtrip():
    cs = Charset.from_texts(["\u095c"])  # precomposed ड़ -> NFC splits into ड + nukta
    assert cs.chars == ["\u0921", "\u093c"]
    assert cs.encode("\u095c") == cs.encode("\u0921\u093c") == [1, 2]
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


def test_collate_pads_to_widest_or_multiple(tiny_dataset):
    cs = Charset.from_texts(["abcd"])
    ds = LineDataset(tiny_dataset / "train.jsonl", cs, height=32)
    x, widths, targets, tlens, ids = collate([ds[0], ds[1]])
    assert x.shape[:3] == (2, 1, 32) and x.shape[3] == int(widths.max())
    assert targets.numel() == int(tlens.sum()) and len(ids) == 2
    x32, w32, *_ = collate([ds[0], ds[1]], pad_multiple=32)
    assert x32.shape[3] % 32 == 0 and x32.shape[3] >= int(w32.max())
    assert (w32 == widths).all()  # true widths unchanged -> CTC lengths unaffected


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
    assert (run / "best.pt").exists() and len(
        (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    ) == 2
    assert "val CER" in (run / "train.log").read_text(encoding="utf-8")

    preds = predict.predict(
        str(run / "best.pt"), str(tiny_dataset / "test.jsonl"), device_name="cpu", workers=0
    )
    assert {p["id"] for p in preds} == {"tiny-test-000000", "tiny-test-000001"}
    assert all(0.0 <= p["confidence"] <= 1.0 and p["seconds"] >= 0 for p in preds)

    pfile = tmp_path / "preds.jsonl"
    pfile.write_text("".join(json.dumps(p) + "\n" for p in preds), encoding="utf-8")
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
    assert len((run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()) == 3


def test_augmented_image_keeps_height_and_range(tiny_dataset):
    import random

    path = tiny_dataset / "images" / "train" / "tiny-train-000000.png"
    for seed in range(20):
        arr = load_image(path, 32, rng=random.Random(seed))
        assert arr.shape[0] == 32 and arr.min() >= 0.0 and arr.max() <= 1.0


def test_eval_loading_is_deterministic(tiny_dataset):
    path = tiny_dataset / "images" / "val" / "tiny-val-000000.png"
    assert (load_image(path, 32) == load_image(path, 32)).all()


def test_augment_never_crops_ink():
    import random

    im = Image.new("L", (60, 24), 255)
    im.paste(0, (55, 0, 60, 5))  # 5x5 ink blob, top-right: first to fall off a bad shear
    im.paste(0, (0, 19, 5, 24))  # and bottom-left
    for seed in range(50):
        out = augment(im, random.Random(seed))
        third = out.width // 3
        left = out.crop((0, 0, third, out.height))
        right = out.crop((out.width - third, 0, out.width, out.height))
        assert left.getextrema()[0] < 128 and right.getextrema()[0] < 128


def test_train_dataset_augments_by_default_and_can_be_disabled(tiny_dataset):
    cs = Charset.from_texts(["abcd"])
    m = tiny_dataset / "train.jsonl"
    assert LineDataset(m, cs, 32, train=True).augment
    assert not LineDataset(m, cs, 32, train=True, augment=False).augment
    assert not LineDataset(m, cs, 32).augment


def test_augment_path_shrinks_tall_images_first(tmp_path):
    import random

    tall = Image.new("L", (900, 300), 255)
    draw = ImageDraw.Draw(tall)
    for x in range(60, 840, 120):  # pen-like strokes ~12 px wide, like a 300 px tall scan
        draw.line([(x, 60), (x + 60, 240)], fill=0, width=12)
    p = tmp_path / "tall.png"
    tall.save(p)
    for seed in range(10):
        arr = load_image(p, 64, rng=random.Random(seed))
        assert arr.shape[0] == 64 and arr.max() > 0.3  # still has ink after shrink + augment


def test_max_pool_and_ctc_shortcut_shapes():
    model = CRNN(n_classes=10, pool="max", ctc_shortcut=True)
    out, aux = model(torch.zeros(2, 1, 64, 200), return_shortcut=True)
    assert out.shape == aux.shape == (50, 2, 10)
    assert model(torch.zeros(1, 1, 64, 64)).shape == (16, 1, 10)  # default call: logits only


def test_no_shortcut_returns_none_and_bad_pool_rejected():
    _, aux = CRNN(n_classes=10)(torch.zeros(1, 1, 64, 64), return_shortcut=True)
    assert aux is None
    with pytest.raises(ValueError):
        CRNN(10, pool="median")


def test_confidence_ignores_confident_blank_frames():
    from htr.recog.infer import decode_batch

    cs = Charset(["a"])
    # 4 frames: blank (p~1), 'a' (p=0.6), blank (p~1), blank (p~1)
    probs = torch.tensor([[0.99, 0.01], [0.4, 0.6], [0.99, 0.01], [0.99, 0.01]])
    logits = probs.log().unsqueeze(1)  # (T, B=1, C)
    texts, confs = decode_batch(logits, torch.tensor([4]), cs)
    assert texts == ["a"] and confs[0] == pytest.approx(0.6, abs=1e-4)


def test_log_probs_batch_rows_are_normalized():
    from htr.recog.infer import log_probs_batch

    lps = log_probs_batch(torch.randn(20, 2, 7), torch.tensor([20, 9]))
    assert lps[0].shape == (20, 7) and lps[1].shape == (9, 7)
    assert abs(float(torch.tensor(lps[1]).exp().sum(1).mean()) - 1.0) < 1e-5


def test_b0_checkpoint_without_new_config_keys_still_loads(tmp_path):
    from htr.recog.infer import load_checkpoint

    cs = Charset(["a", "b"])
    model = CRNN(len(cs), height=32, hidden=16)
    torch.save(
        {"model": model.state_dict(), "charset": cs.chars, "config": {"height": 32, "hidden": 16}},
        tmp_path / "b0.pt",
    )
    loaded, _, _ = load_checkpoint(tmp_path / "b0.pt", torch.device("cpu"))
    assert loaded.pool == "avg" and loaded.shortcut is None


def test_train_with_max_pool_and_shortcut_end_to_end(tiny_dataset, tmp_path):
    from htr.recog import predict, train
    from htr.recog.infer import load_checkpoint

    runs = tmp_path / "runs"
    train.main(
        [
            "--data",
            str(tiny_dataset),
            "--name",
            "bp",
            "--out",
            str(runs),
            "--epochs",
            "1",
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
            "--pool",
            "max",
            "--ctc-shortcut",
        ]
    )
    model, _, cfg = load_checkpoint(runs / "bp" / "best.pt", torch.device("cpu"))
    assert cfg["pool"] == "max" and cfg["ctc_shortcut"] and model.shortcut is not None
    preds = predict.predict(
        str(runs / "bp" / "best.pt"), str(tiny_dataset / "test.jsonl"), device_name="cpu", workers=0
    )
    assert len(preds) == 2


def test_noise_level_gain_does_not_count_as_new_best(tiny_dataset, tmp_path, monkeypatch):
    """With min-delta, a 0.02% relative 'improvement' must not reset early stopping."""
    from htr.recog import train

    cers = iter([0.0630410, 0.0630280, 0.0631, 0.0629])  # 74 -> 87-style tie, then noise
    monkeypatch.setattr(
        train, "evaluate", lambda *a, **k: {"cer": next(cers), "wer": 0.25, "exact_match": 0.7}
    )
    runs = tmp_path / "runs"
    train.main(
        [
            "--data",
            str(tiny_dataset),
            "--name",
            "md",
            "--out",
            str(runs),
            "--epochs",
            "4",
            "--batch-size",
            "4",
            "--height",
            "32",
            "--hidden",
            "16",
            "--workers",
            "0",
            "--device",
            "cpu",
            "--patience",
            "3",
        ]
    )
    log = (runs / "md" / "train.log").read_text(encoding="utf-8")
    assert log.count("*best") == 1  # only epoch 1; later tiny gains are ignored
    assert "early stop" in log


class _Payload:
    def __reduce__(self):
        return (print, ("unpickled",))


def test_checkpoint_loading_refuses_arbitrary_objects(tmp_path, capsys):
    from htr.recog.infer import load_checkpoint

    torch.save({"model": {}, "charset": ["a"], "config": {}, "x": _Payload()}, tmp_path / "bad.pt")
    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint(tmp_path / "bad.pt", torch.device("cpu"))
    assert "unpickled" not in capsys.readouterr().out


def test_resume_of_finished_run_is_a_no_op(tiny_dataset, tmp_path):
    from htr.recog import train

    args = [
        "--data",
        str(tiny_dataset),
        "--name",
        "fin",
        "--out",
        str(tmp_path / "runs"),
        "--epochs",
        "3",
        "--batch-size",
        "4",
        "--height",
        "32",
        "--hidden",
        "16",
        "--workers",
        "0",
        "--device",
        "cpu",
        "--patience",
        "1",
        "--min-delta",
        "0.99",
    ]
    train.main(args)  # min-delta 0.99: nothing after epoch 1 counts -> stops after epoch 2
    metrics = tmp_path / "runs" / "fin" / "metrics.jsonl"
    n = len(metrics.read_text(encoding="utf-8").splitlines())
    train.main([*args, "--resume"])
    assert len(metrics.read_text(encoding="utf-8").splitlines()) == n  # no extra epoch
    assert "nothing to do" in (tmp_path / "runs" / "fin" / "train.log").read_text(encoding="utf-8")


def test_width_stride_2_doubles_frames():
    model = CRNN(n_classes=10, width_stride=2)
    assert model(torch.zeros(2, 1, 64, 200)).shape == (100, 2, 10)
    assert CRNN.output_lengths(torch.tensor([200, 7]), 2).tolist() == [100, 3]
    with pytest.raises(ValueError):
        CRNN(10, width_stride=3)


def test_margin_adds_blank_columns(tiny_dataset):
    cs = Charset.from_texts(["abcd"])
    plain = LineDataset(tiny_dataset / "val.jsonl", cs, height=32)
    padded = LineDataset(tiny_dataset / "val.jsonl", cs, height=32, margin=8)
    assert [w + 16 for w in plain.widths] == padded.widths
    img = padded[0][0]
    assert img.shape[1] == plain[0][0].shape[1] + 16
    assert float(img[:, :8].abs().sum()) == 0 and float(img[:, -8:].abs().sum()) == 0


def test_train_fraction_is_a_seeded_subset(tiny_dataset):
    cs = Charset.from_texts(["abcd"])
    m = tiny_dataset / "train.jsonl"
    half = LineDataset(m, cs, 32, fraction=0.5, seed=3)
    again = LineDataset(m, cs, 32, fraction=0.5, seed=3)
    full = LineDataset(m, cs, 32)
    assert len(half) == len(full) // 2
    assert [s.id for s in half.samples] == [s.id for s in again.samples]
    assert {s.id for s in half.samples} <= {s.id for s in full.samples}
    with pytest.raises(ValueError):
        LineDataset(m, cs, 32, fraction=0)


def test_b1_options_train_load_and_dump_logprobs(tiny_dataset, tmp_path):
    import numpy as np

    from htr.recog import predict, train
    from htr.recog.infer import load_checkpoint

    runs = tmp_path / "runs"
    train.main(
        [
            "--data", str(tiny_dataset), "--name", "b1", "--out", str(runs),
            "--epochs", "1", "--batch-size", "4", "--height", "32", "--hidden", "16",
            "--workers", "0", "--device", "cpu",
            "--width-stride", "2", "--margin", "8", "--train-fraction", "0.5",
        ]
    )  # fmt: skip
    model, cs, cfg = load_checkpoint(runs / "b1" / "best.pt", torch.device("cpu"))
    assert model.width_stride == 2 and cfg["margin"] == 8 and cfg["train_fraction"] == 0.5
    npz = tmp_path / "lp.npz"
    preds = predict.predict(
        str(runs / "b1" / "best.pt"),
        str(tiny_dataset / "test.jsonl"),
        device_name="cpu",
        workers=0,
        save_logprobs=str(npz),
    )
    with np.load(npz) as z:
        assert list(z["_charset"]) == cs.chars
        ds = LineDataset(tiny_dataset / "test.jsonl", cs, 32, margin=8)
        width = {s.id: w for s, w in zip(ds.samples, ds.widths, strict=True)}
        for p in preds:
            assert z[p["id"]].shape == (width[p["id"]] // 2, len(cs))
            assert z[p["id"]].dtype == np.float16


def test_virtual_epochs_repeat_a_subset_to_the_full_schedule():
    s = WidthBucketSampler([5, 1, 9, 3], batch_size=2, shuffle=True, seed=0, epoch_size=10)
    batches = list(s)
    assert len(s) == len(batches) == 5
    seen = [i for b in batches for i in b]
    assert len(seen) == 10 and set(seen) == {0, 1, 2, 3}
    assert len(list(WidthBucketSampler([5, 1, 9], batch_size=2))) == 2  # default: one pass


def test_ctc_min_frames_counts_blank_between_repeats():
    from htr.recog.train import ctc_min_frames

    targets = torch.tensor([1, 1, 2, 3, 3, 3, 4])  # "aab" + "ccc" ... lengths 3 and 4
    assert ctc_min_frames(targets, torch.tensor([3, 4])).tolist() == [4, 6]


def _tiny_args(data, runs, *extra):
    return [
        "--data", str(data), "--name", "t", "--out", str(runs), "--epochs", "1",
        "--batch-size", "4", "--height", "32", "--hidden", "16", "--workers", "0",
        "--device", "cpu", *extra,
    ]  # fmt: skip


def test_used_run_folder_needs_resume_or_overwrite(tiny_dataset, tmp_path):
    from htr.recog import train

    args = _tiny_args(tiny_dataset, tmp_path / "runs")
    run = tmp_path / "runs" / "t"
    train.main(args)
    first = (run / "metrics.jsonl").read_bytes()
    with pytest.raises(SystemExit, match="--resume or --overwrite"):
        train.main(args)
    assert (run / "metrics.jsonl").read_bytes() == first  # untouched

    train.main([*args, "--overwrite"])
    old = list(run.glob("old-*"))
    assert len(old) == 1 and (old[0] / "metrics.jsonl").read_bytes() == first
    assert (old[0] / "best.pt").exists()
    assert len((run / "metrics.jsonl").read_text(encoding="utf-8").splitlines()) == 1


def test_a_folder_with_only_a_checkpoint_counts_as_used(tiny_dataset, tmp_path):
    """E.g. a downloaded best.pt: training must not replace it without a word."""
    from htr.recog import train

    args = _tiny_args(tiny_dataset, tmp_path / "runs")
    run = tmp_path / "runs" / "t"
    run.mkdir(parents=True)
    (run / "best.pt").write_bytes(b"a checkpoint from elsewhere")
    with pytest.raises(SystemExit, match="--resume or --overwrite"):
        train.main(args)
    with pytest.raises(SystemExit, match="no last.pt"):
        train.main([*args, "--resume"])
    assert (run / "best.pt").read_bytes() == b"a checkpoint from elsewhere"

    train.main([*args, "--overwrite"])
    (old,) = run.glob("old-*")
    assert (old / "best.pt").read_bytes() == b"a checkpoint from elsewhere"


def test_resume_without_checkpoint_stops_but_an_empty_folder_starts(tiny_dataset, tmp_path):
    from htr.recog import train

    args = _tiny_args(tiny_dataset, tmp_path / "runs", "--resume")
    train.main(args)  # queues always pass --resume: a fresh folder just starts
    (tmp_path / "runs" / "t" / "last.pt").unlink()
    with pytest.raises(SystemExit, match="no last.pt"):
        train.main(args)


def test_run_records_how_it_was_started(tiny_dataset, tmp_path):
    from htr.recog import train

    args = _tiny_args(tiny_dataset, tmp_path / "runs")
    run = tmp_path / "runs" / "t"
    train.main(args)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    info = cfg["provenance"]
    assert cfg["seed"] == 0 and cfg["train_pad_multiple"] == 32
    assert "--name t" in info["command"] and info["commit"] and info["device"] == "cpu"
    assert info["torch"] == torch.__version__
    first = (run / "train.log").read_text(encoding="utf-8").splitlines()[0]
    assert info["command"] in first and f"commit {info['commit']}" in first and "seed 0" in first
    for name in ("best.pt", "last.pt"):  # plain types only: both load without unpickling code
        ckpt = torch.load(run / name, weights_only=True)
        assert ckpt["epoch"] == 1
    ckpt = torch.load(run / "best.pt", weights_only=True)
    assert ckpt["provenance"]["commit"] == info["commit"]

    # a resume keeps config.json, logs the launch and says which arguments changed
    train.main([*args, "--epochs", "2", "--resume"])
    assert json.loads((run / "config.json").read_text(encoding="utf-8")) == cfg
    assert len((run / "launches.jsonl").read_text(encoding="utf-8").splitlines()) == 2
    assert "epochs 1 -> 2" in (run / "train.log").read_text(encoding="utf-8")


def test_run_started_without_cuda_resumes_with_the_grad_scaler_on(
    tiny_dataset, tmp_path, monkeypatch
):
    """Without CUDA the scaler is off and saves an empty state, which a live scaler refuses."""
    from htr.recog import train

    args = _tiny_args(tiny_dataset, tmp_path / "runs")
    train.main(args)
    last = tmp_path / "runs" / "t" / "last.pt"
    assert torch.load(last, weights_only=True)["scaler"] == {}

    real = torch.amp.GradScaler  # a live scaler on the CPU stands in for CUDA
    monkeypatch.setattr(torch.amp, "GradScaler", lambda *a, **k: real("cpu", enabled=True))
    train.main([*args, "--epochs", "2", "--resume"])
    ck = torch.load(last, weights_only=True)
    assert ck["epoch"] == 2 and ck["scaler"]["scale"] > 0


@pytest.mark.skipif(
    sys.platform != "win32"
    or not torch.cuda.is_available()
    or os.environ.get("HTR_CUDA_TESTS") != "1",
    reason="the crash at process exit needs Windows and a CUDA GPU; uses the GPU: set HTR_CUDA_TESTS=1",
)
def test_finished_cuda_run_exits_with_code_0(tiny_dataset, tmp_path):
    args = _tiny_args(tiny_dataset, tmp_path / "runs", "--device", "cuda", "--workers", "2")
    cmd = [sys.executable, "-m", "htr.recog.train", *args]
    r = subprocess.run(cmd, capture_output=True, timeout=600)
    err = r.stderr.decode("utf-8", "replace")
    assert r.returncode == 0, f"{r.returncode & 0xFFFFFFFF:#x}\n{err}"
    run = tmp_path / "runs" / "t"
    assert "best val CER" in (run / "train.log").read_text(encoding="utf-8")  # last line survives
    assert b"best val CER" in r.stdout
    torch.load(run / "best.pt", map_location="cpu", weights_only=True)


def test_git_state_without_a_repo(tmp_path):
    from htr.provenance import git_state

    assert git_state(tmp_path) == {"commit": "unknown", "dirty": None}


def test_git_state_ignores_a_repo_around_the_source(tmp_path):
    """Source unpacked inside another project must not record that project's commit."""
    from htr.provenance import git_state

    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@example.com"]
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run(
        [*git, "-c", "commit.gpgsign=false", "commit", "-q", "--allow-empty", "-m", "x"], check=True
    )
    inner = tmp_path / "vendored"
    inner.mkdir()
    assert git_state(tmp_path)["commit"] != "unknown"
    assert git_state(inner) == {"commit": "unknown", "dirty": None}


def test_inference_pads_like_training_with_true_output_lengths(tiny_dataset, tmp_path):
    """Padding changes what the model sees, never how many frames are decoded."""
    import numpy as np

    from htr.recog import predict, train

    train.main(_tiny_args(tiny_dataset, tmp_path / "runs"))
    ckpt = str(tmp_path / "runs" / "t" / "best.pt")
    manifest = str(tiny_dataset / "test.jsonl")
    seen: dict[int, list[int]] = {}
    forward = CRNN.forward

    for multiple in (1, 32):
        widths = seen.setdefault(multiple, [])

        def spy(self, x, *a, _widths=widths, **k):
            _widths.append(x.shape[-1])
            return forward(self, x, *a, **k)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(CRNN, "forward", spy)
            predict.predict(
                ckpt, manifest, batch_size=1, device_name="cpu", workers=0,
                save_logprobs=str(tmp_path / f"{multiple}.npz"), pad_multiple=multiple,
            )  # fmt: skip
    assert seen[32] == [-(-w // 32) * 32 for w in seen[1]] and seen[32] != seen[1]
    with np.load(tmp_path / "1.npz") as a, np.load(tmp_path / "32.npz") as b:
        assert all(a[k].shape == b[k].shape for k in a.files)


def test_lm_tune_refuses_test_samples(tiny_dataset, tmp_path, capsys):
    from htr.recog import lm_tune

    with pytest.raises(SystemExit):
        lm_tune.main(
            [
                "--ckpt", "none.pt", "--manifest", str(tiny_dataset / "test.jsonl"),
                "--lm", "none.gz", "--out", str(tmp_path / "x.json"),
            ]
        )  # fmt: skip
    assert "tune on val" in capsys.readouterr().err


def test_lm_tune_sees_the_same_log_probs_as_predict(tiny_dataset, tmp_path):
    """Tuned weights only transfer if tuning and prediction run the model the same way."""
    import numpy as np

    from htr.recog import lm_tune, predict, train

    train.main(_tiny_args(tiny_dataset, tmp_path / "runs"))
    ckpt, val = str(tmp_path / "runs" / "t" / "best.pt"), str(tiny_dataset / "val.jsonl")
    lps, *_ = lm_tune.collect(ckpt, val, "cpu")
    npz = tmp_path / "lp.npz"
    preds = predict.predict(ckpt, val, device_name="cpu", workers=0, save_logprobs=str(npz))
    with np.load(npz) as z:
        for lp, p in zip(lps, preds, strict=True):
            assert np.allclose(lp, z[p["id"]], atol=1e-2)


def test_score_records_where_it_came_from(tiny_dataset, tmp_path):
    from htr.eval import run as eval_run
    from htr.recog import predict, train

    train.main(_tiny_args(tiny_dataset, tmp_path / "runs"))
    ckpt, manifest = str(tmp_path / "runs" / "t" / "best.pt"), str(tiny_dataset / "val.jsonl")
    out, scored = str(tmp_path / "p.jsonl"), tmp_path / "score.json"
    common = ["--ckpt", ckpt, "--manifest", manifest, "--out", out, "--device", "cpu"]
    predict.main([*common, "--workers", "0"])
    eval_run.main(["--manifest", manifest, "--predictions", out, "--out", str(scored)])
    r = json.loads(scored.read_text(encoding="utf-8"))
    made = r["prediction_run"]
    assert r["scored_at"]["commit"] == made["commit"] == made["trained_at_commit"]
    assert made["checkpoint"].endswith("t/best.pt") and made["checkpoint_epoch"] == 1
    assert made["manifest"] == r["manifest"] == manifest
    assert (made["batch_size"], made["pad_multiple"]) == (1, 32)


def test_checkpoint_info_never_unpickles_code(tmp_path):
    import pickle

    from htr.recog.infer import checkpoint_info

    torch.save({"epoch": 1, "x": tmp_path}, tmp_path / "odd.pt")  # a Path is not a plain type
    with pytest.raises(pickle.UnpicklingError):
        checkpoint_info(tmp_path / "odd.pt")


@pytest.mark.parametrize("pack", [True, False])
def test_packed_model_output_does_not_depend_on_the_batch(tiny_dataset, pack):
    """Recipe v2: with packing (and the blank tail it needs), a line reads the same alone or in a
    batch of wider lines. Without packing the BiLSTM reads the padding and outputs change."""
    from htr.recog.model import PACK_TAIL

    torch.manual_seed(0)
    cs = Charset.from_texts(["cab", "bad", "dab", "add"])
    ds = LineDataset(tiny_dataset / "train.jsonl", cs, height=32)
    items = [ds[i] for i in range(8)]
    model = CRNN(len(cs), height=32, hidden=16, pack=pack).eval()
    tail = PACK_TAIL if pack else 0
    with torch.no_grad():
        xb, wb, *_ = collate(items, 32, tail)
        xb = torch.cat([xb, torch.zeros(*xb.shape[:3], 96)], 3)  # a much wider batch
        batched = model(xb, wb)
        worst = 0.0
        for k, it in enumerate(items):
            x1, w1, *_ = collate([it], 32, tail)
            t = int(CRNN.output_lengths(w1)[0])
            worst = max(worst, float((model(x1, w1)[:t, 0] - batched[:t, k]).abs().max()))
    if pack:
        assert worst < 1e-4
    else:
        assert worst > 1e-3  # the check above has teeth


def test_recipe_v2_flags_reach_the_checkpoint(tiny_dataset, tmp_path):
    from htr.recog import train

    runs = tmp_path / "runs"
    train.main(_tiny_args(tiny_dataset, runs, "--pack", "--sched-threshold", "0.005"))
    ck = torch.load(runs / "t" / "best.pt", map_location="cpu", weights_only=True)
    assert ck["config"]["pack"] is True and ck["config"]["sched_threshold"] == 0.005
    from htr.recog.infer import load_checkpoint, pad_tail
    from htr.recog.model import PACK_TAIL

    model, _, cfg = load_checkpoint(runs / "t" / "best.pt", torch.device("cpu"))
    assert model.pack and pad_tail(cfg) == PACK_TAIL
