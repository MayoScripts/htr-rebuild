"""Character n-gram language model and CTC prefix beam search with shallow fusion.

The LM is an interpolated Kneser-Ney character model (numpy + stdlib only):

    P(w | h) = max(c(h, w) - D, 0) / c(h) + D * N1+(h, .) / c(h) * P(w | h[1:])

Highest order uses raw counts, lower orders use continuation counts (except
n-grams that start with the sentence-start pad, which keep raw counts, as in
KenLM). The recursion bottoms out in a uniform distribution over the
vocabulary plus EOS, so every character gets a nonzero probability.

Build from a manifest:

    python -m htr.recog.lm build --manifest data/iam/train.jsonl --order 6 \
        --out runs/lm/iam-char6.json.gz
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from htr.eval.metrics import normalize, score

# Internal single-character sentinels (Unicode private use area) so every
# context is a plain string and the hot path can slice strings.
_BOS = ""
_EOS = ""
_FORMAT = "htr-char-ngram-v1"


class CharNGramLM:
    """Interpolated Kneser-Ney character n-gram LM."""

    EOS: str = "</s>"

    def __init__(self, order: int = 6):
        if order < 1:
            raise ValueError("order must be >= 1")
        self.order = order
        self.vocab: list[str] = []  # training characters, sorted
        self.discounts: list[float] = []  # discounts[k]: n-grams with k context tokens
        # tables[k]: context (len k) -> (total, n_types, {token: effective count})
        self.tables: list[dict[str, tuple[int, int, dict[str, int]]]] = [{} for _ in range(order)]
        self._finalize()

    def _finalize(self) -> None:
        """Rebuild token index and clear caches after vocab/tables change."""
        self._tokens = [*self.vocab, _EOS]  # the distribution's support
        self._index = {t: i for i, t in enumerate(self._tokens)}
        self._oov = len(self._tokens)  # extra slot: mass an unseen char would get
        self._cache: dict[str, np.ndarray] = {}
        self._pcache: dict[str, np.ndarray] = {}
        self._uniform = np.full(self._oov + 1, 1.0 / len(self._tokens))

    # ------------------------------------------------------------------ training
    @classmethod
    def train(cls, texts: Iterable[str], order: int = 6) -> CharNGramLM:
        """Count n-grams over NFC-normalized lines (BOS-padded, EOS-terminated)."""
        lm = cls(order)
        n = order
        raw: list[Counter[str]] = [Counter() for _ in range(n + 1)]  # raw[m]: m-grams
        vocab: set[str] = set()
        pad = _BOS * (n - 1)
        for text in texts:
            text = normalize(text)
            if not text:
                continue
            if _BOS in text or _EOS in text:
                raise ValueError("text contains reserved private-use sentinel characters")
            vocab.update(text)
            s = pad + text + _EOS
            for i in range(n - 1, len(s)):
                for m in range(1, n + 1):
                    raw[m][s[i - m + 1 : i + 1]] += 1
        if not vocab:
            raise ValueError("no training text")

        # Effective counts: raw for the top order and BOS-initial grams, else
        # continuation counts N1+(. g) = distinct left extensions seen.
        eff: list[dict[str, int]] = [{} for _ in range(n + 1)]
        eff[n] = dict(raw[n])
        for m in range(n - 1, 0, -1):
            cont: Counter[str] = Counter(g[1:] for g in raw[m + 1])
            eff[m] = {g: (c if g[0] == _BOS else cont[g]) for g, c in raw[m].items()}

        lm.vocab = sorted(vocab)
        lm.discounts = []
        for m in range(1, n + 1):
            hist = Counter(eff[m].values())
            n1, n2 = hist.get(1, 0), hist.get(2, 0)
            d = n1 / (n1 + 2 * n2) if n1 and n2 else 0.5
            lm.discounts.append(min(max(d, 0.05), 0.95))
            grouped: dict[str, dict[str, int]] = defaultdict(dict)
            for g, c in eff[m].items():
                grouped[g[:-1]][g[-1]] = c
            lm.tables[m - 1] = {h: (sum(d_.values()), len(d_), d_) for h, d_ in grouped.items()}
        lm._finalize()
        return lm

    # ------------------------------------------------------------------- scoring
    def _context(self, context: str) -> str:
        k = self.order - 1
        if k == 0:
            return ""
        ctx = context[-k:]
        return _BOS * (k - len(ctx)) + ctx if len(ctx) < k else ctx

    def _pvec(self, h: str) -> np.ndarray:
        """Probabilities over vocab + EOS (+ OOV slot) given context ``h`` (memoized)."""
        v = self._pcache.get(h)
        if v is not None:
            return v
        lower = self._pvec(h[1:]) if h else self._uniform
        entry = self.tables[len(h)].get(h)
        if entry is None:
            v = lower  # unseen context: P(w | h) = P(w | h[1:])
        else:
            total, n_types, counts = entry
            d = self.discounts[len(h)]
            idx = np.fromiter((self._index[t] for t in counts), np.int64, len(counts))
            cnt = np.fromiter(counts.values(), np.float64, len(counts))
            v = lower * (d * n_types / total)
            v[idx] += (cnt - d) / total
        self._pcache[h] = v
        return v

    def _logvec(self, ctx: str) -> np.ndarray:
        """Log-probs over vocab + EOS (+ OOV slot) for a padded context of length order-1."""
        vec = self._cache.get(ctx)
        if vec is not None:
            return vec
        if len(self._pcache) > 500_000:
            self._cache.clear()
            self._pcache.clear()
        vec = np.log(self._pvec(ctx))
        self._cache[ctx] = vec
        return vec
        p = np.full(len(self._tokens) + 1, 1.0 / len(self._tokens))
        for k in range(self.order):
            h = ctx[len(ctx) - k :] if k else ""
            entry = self.tables[k].get(h)
            if entry is None:
                break  # longer contexts are unseen too: P(w|h) = P(w|h[1:])
            total, n_types, counts = entry
            d = self.discounts[k]
            num = d * n_types * p
            for tok, c in counts.items():
                num[self._index[tok]] += c - d
            p = num / total
        vec = np.log(p)
        if len(self._cache) > 200_000:
            self._cache.clear()
        self._cache[ctx] = vec
        return vec

    def token_index(self, char: str) -> int:
        """Position of ``char`` in the vectors from ``_logvec`` (OOV slot if unseen)."""
        if char == self.EOS:
            char = _EOS
        return self._index.get(char, self._oov)

    def logprob(self, context: str, char: str) -> float:
        """Natural-log P(char | last order-1 chars of context); ``char`` may be ``EOS``."""
        return float(self._logvec(self._context(context))[self.token_index(char)])

    # ------------------------------------------------------------------- storage
    def save(self, path: Path | str) -> None:
        """Write gzip-compressed JSON (counts only; totals are recomputed on load)."""
        obj = {
            "format": _FORMAT,
            "order": self.order,
            "vocab": self.vocab,
            "discounts": self.discounts,
            "counts": [{h: e[2] for h, e in table.items()} for table in self.tables],
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        path.write_bytes(gzip.compress(data, compresslevel=6))

    @classmethod
    def load(cls, path: Path | str) -> CharNGramLM:
        obj = json.loads(gzip.decompress(Path(path).read_bytes()).decode("utf-8"))
        if obj.get("format") != _FORMAT:
            raise ValueError(f"{path}: not a {_FORMAT} file")
        lm = cls(int(obj["order"]))
        lm.vocab = list(obj["vocab"])
        lm.discounts = [float(d) for d in obj["discounts"]]
        lm.tables = [
            {h: (sum(c.values()), len(c), c) for h, c in table.items()} for table in obj["counts"]
        ]
        lm._finalize()
        return lm


# ------------------------------------------------------------------- decoding
def ctc_beam_search(
    log_probs: np.ndarray,
    chars: list[str],
    lm: CharNGramLM | None = None,
    alpha: float = 0.5,
    beta: float = 1.0,
    beam_width: int = 16,
    prune_logp: float = -10.0,
) -> tuple[str, float]:
    """CTC prefix beam search over (T, C) log-probs (index 0 = blank), optional LM fusion.

    Score of a prefix = log P_ctc(prefix) + alpha * log P_lm(prefix) + beta * len(prefix);
    at the end alpha * log P_lm(EOS | prefix) is added. Returns (text, score).

    Each frame is vectorized over (beams x classes): distinct beams extended by
    distinct characters give distinct strings, so the only merges are an
    extension landing on another live beam (e.g. "a" + "b" vs beam "ab").
    """
    lp = np.asarray(log_probs, dtype=np.float64)
    n_cls = len(chars) + 1
    if lp.ndim != 2 or lp.shape[1] != n_cls:
        raise ValueError(f"expected (T, {n_cls}) log-probs, got {lp.shape}")
    neg = -np.inf

    ext_cache: dict[str, np.ndarray] = {}  # prefix -> LM bonus for appending each char
    zero_bonus = np.zeros(n_cls - 1)
    if lm is not None:
        cmap = np.array([lm.token_index(c) for c in chars], dtype=np.int64)
        eos_i = lm.token_index(CharNGramLM.EOS)

    def bonus(prefix: str) -> np.ndarray:
        if lm is None:
            return zero_bonus
        v = ext_cache.get(prefix)
        if v is None:
            v = alpha * lm._logvec(lm._context(prefix))[cmap] + beta
            ext_cache[prefix] = v
        return v

    # live beams, parallel arrays
    prefixes = [""]
    pb = np.array([0.0])  # log P(prefix, path ends in blank)
    pnb = np.array([neg])  # log P(prefix, path ends in its last char)
    last = np.array([0], dtype=np.int64)  # last class of the prefix (0 = empty)
    lms = np.array([0.0])  # accumulated LM score (alpha * log P_lm + beta * len)

    for t in range(lp.shape[0]):
        row = lp[t].copy()
        row[1:][row[1:] < prune_logp] = neg
        n_b = len(prefixes)
        tot = np.logaddexp(pb, pnb)
        rows = np.arange(n_b)

        stay_pb = tot + row[0]
        stay_pnb = np.where(last > 0, pnb + row[last], neg)  # repeat collapses

        ext = tot[:, None] + row[None, 1:]  # (B, C-1)
        rep = last > 0
        ext[rows[rep], last[rep] - 1] = pb[rep] + row[last[rep]]  # repeat needs a blank

        # extensions that land on another live beam merge into it
        pos = {p: i for i, p in enumerate(prefixes)}
        for j, p in enumerate(prefixes):
            i = pos.get(p[:-1]) if p else None
            if i is not None:
                k = last[j] - 1
                stay_pnb[j] = np.logaddexp(stay_pnb[j], ext[i, k])
                ext[i, k] = neg

        ext_lms = lms[:, None] + np.stack([bonus(p) for p in prefixes])
        cand = np.concatenate([np.logaddexp(stay_pb, stay_pnb) + lms, (ext + ext_lms).ravel()])
        n_keep = min(beam_width, int(np.isfinite(cand).sum()))
        top = (
            np.argpartition(-cand, n_keep - 1)[:n_keep]
            if n_keep < len(cand)
            else np.arange(len(cand))
        )
        top = top[np.isfinite(cand[top])]

        new_prefixes, new_pb, new_pnb, new_last, new_lms = [], [], [], [], []
        for idx in top.tolist():
            if idx < n_b:
                new_prefixes.append(prefixes[idx])
                new_pb.append(stay_pb[idx])
                new_pnb.append(stay_pnb[idx])
                new_last.append(last[idx])
                new_lms.append(lms[idx])
            else:
                i, k = divmod(idx - n_b, n_cls - 1)
                new_prefixes.append(prefixes[i] + chars[k])
                new_pb.append(neg)
                new_pnb.append(ext[i, k])
                new_last.append(k + 1)
                new_lms.append(ext_lms[i, k])
        prefixes = new_prefixes
        pb, pnb = np.array(new_pb), np.array(new_pnb)
        last, lms = np.array(new_last, dtype=np.int64), np.array(new_lms)

    final = np.logaddexp(pb, pnb) + lms
    if lm is not None:
        final = final + alpha * np.array(
            [lm._logvec(lm._context(p))[eos_i] for p in prefixes], dtype=np.float64
        )
    best = int(np.argmax(final))
    return prefixes[best], float(final[best])


def tune(
    lp_list: list[np.ndarray],
    refs: list[str],
    chars: list[str],
    lm: CharNGramLM,
    alphas=(0.3, 0.5, 0.8, 1.0),
    betas=(0.0, 0.5, 1.0, 2.0),
    beam_width: int = 16,
) -> dict:
    """Grid-search (alpha, beta) by corpus CER; returns {"alpha", "beta", "cer", "grid"}."""
    if len(lp_list) != len(refs):
        raise ValueError("lp_list and refs differ in length")
    best: dict = {}
    grid = []
    for a in alphas:
        for b in betas:
            hyps = [ctc_beam_search(lp, chars, lm, a, b, beam_width)[0] for lp in lp_list]
            c = score(refs, hyps).cer
            grid.append({"alpha": a, "beta": b, "cer": c})
            if not best or c < best["cer"]:
                best = {"alpha": a, "beta": b, "cer": c}
    return {**best, "grid": grid}


# ------------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="train a character n-gram LM from manifest text")
    b.add_argument("--manifest", required=True, action="append", help="JSONL manifest (repeatable)")
    b.add_argument("--order", type=int, default=6)
    b.add_argument("--out", required=True, help="output path (.json.gz)")
    args = p.parse_args(argv)

    if args.cmd == "build":
        from htr.data.manifest import read_manifest

        texts = [s.text for m in args.manifest for s in read_manifest(m)]
        t0 = time.perf_counter()
        lm = CharNGramLM.train(texts, order=args.order)
        lm.save(args.out)
        dt = time.perf_counter() - t0
        sizes = [sum(e[1] for e in tab.values()) for tab in lm.tables]
        print(
            f"lines={len(texts)} vocab={len(lm.vocab)} order={lm.order} "
            f"ngrams/order={sizes} discounts={[round(d, 3) for d in lm.discounts]}"
        )
        print(f"wrote {args.out} ({Path(args.out).stat().st_size / 1e6:.2f} MB) in {dt:.1f}s")


if __name__ == "__main__":
    main()
