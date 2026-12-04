"""Phase 2.3: language-model tone of MD&A (approved Phase 0 decision 7; text source decided 2026-12-04:
the local SRAF cleaned archives 1993-2025, no SEC requests).

Sample: 30 filings per month, 1997:01-2025:12, drawn from the Phase 2 filing universe (operating filers, no
financial or utility SIC, FF48 ex financials and utilities), 10-K and 10-Q forms in proportion to the month's
filings. Candidates are pre-drawn in a fixed random order (seed); a candidate whose MD&A has fewer than
`mdna_min_words` dictionary words (known from our counts) is replaced by the next candidate of the same month and
form family. MD&A: the same rules as text.py on the SRAF Stage One text. Tone: sentence labels from FinBERT-tone;
document tone = (positive - negative sentences) / sentences; the LM dictionary tone of the same MD&A text and the
main-document tone of the same filing are stored alongside.
"""
from __future__ import annotations

import gzip
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import text as tx

log = logging.getLogger(__name__)
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])")
MODEL_REVISION = "4921590d3c0c3832c0efea24c8381ce0bda7844b"   # yiyanghkust/finbert-tone on the Hugging Face Hub


# ---------------------------------------------------------------- sample
def draw_sample(filings: pd.DataFrame, cfg: dict, seed: int, eligible: pd.Series | None = None) -> pd.DataFrame:
    """Per month and form family: candidates in a fixed random order (`rank`) and the family's quota (30 split
    by the month's 10-K share). `eligible` (bool by row, e.g. MD&A long enough) marks usable candidates; the
    sample is the first `quota` eligible candidates in rank order (`chosen`)."""
    lm = cfg["lm"]
    f = filings[~filings["ffind"].isin(cfg["data"]["exclude_ffind_market"])]
    f = f[(f["ym"] >= pd.Period(lm["start"], "M")) & (f["ym"] <= pd.Period(lm["end"], "M"))]
    ok = pd.Series(True, index=f.index) if eligible is None else eligible.reindex(f.index).fillna(False)
    f = f.assign(eligible=ok.values)
    rng = np.random.default_rng(seed)
    out = []
    for ym, g in f.sort_values("acc").groupby("ym"):
        nk = int(round(lm["per_month"] * g["is_10k"].mean()))
        for fam, quota in ((True, nk), (False, lm["per_month"] - nk)):
            h = g[g["is_10k"] == fam]
            if h.empty:
                continue
            h = h.iloc[rng.permutation(len(h))].assign(rank=np.arange(len(h)), quota=quota)
            h["chosen"] = h["eligible"] & (h["eligible"].cumsum() <= quota)
            out.append(h[["acc", "cik", "date", "ym", "form", "ffind", "is_10k", "rank", "quota", "eligible", "chosen"]])
    return pd.concat(out, ignore_index=True)


def archive_of(date: pd.Timestamp) -> str:
    y = date.year
    if y <= 2000:
        return "1993-2000"
    if y <= 2020:
        lo = 2001 + 5 * ((y - 2001) // 5)
        return f"{lo}-{lo + 4}"
    return str(y)


def extract_sample(sample: pd.DataFrame, sraf: Path, out_dir: Path, D: dict, min_words: int) -> pd.DataFrame:
    """Write the MD&A text of every chosen filing to out_dir/<acc>.txt.gz (not in git); cached across runs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    s = sample[sample["chosen"]].copy()
    s["archive"] = pd.to_datetime(s["date"]).map(archive_of)
    rows = []
    for arc, g in s.groupby("archive"):
        todo = {a for a in g["acc"] if not (out_dir / f"{a}.txt.gz").exists()}
        got = tx.read_members(sraf / "cleaned" / f"10-X_C_{arc}.zip", todo) if todo else {}
        for _, c in g.iterrows():
            p = out_dir / f"{c['acc']}.txt.gz"
            if not p.exists() and c["acc"] in got:
                raw, form = got[c["acc"]]
                whole = tx.HEADER.sub(" ", raw)
                m = tx.mdna(tx.EXHIBIT.sub(" ", whole), whole, "Q" not in form.upper(), D, min_words)
                if m is not None:
                    with gzip.open(p, "wt", encoding="utf-8") as fh:
                        fh.write(m)
            rows.append({"acc": c["acc"], "ok": p.exists()})
        log.info("MD&A extracted from %s: %d filings", arc, len(g))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- tone
def sentences(s: str, min_words: int = 5) -> list[str]:
    s = re.sub(r"\s+", " ", s)
    return [x.strip() for x in SENT.split(s) if len(x.split()) >= min_words and re.search(r"[a-z]", x)]


class FinBert:
    def __init__(self, name: str, device: str | None = None, batch: int = 256, max_length: int = 128,
                 half: bool = True):
        """Half precision on MPS is 3.2x faster; on 11,470 MD&A sentences its labels agree with full precision
        for 99.98%. max_length 128 tokens truncates about 2% of sentences (token length p95 94, p99 226)."""
        import torch
        from transformers import BertForSequenceClassification, BertTokenizerFast
        self.torch = torch
        self.dev = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        # the model repo ships only vocab.txt (uncased FinVocab): build the WordPiece tokenizer explicitly
        from huggingface_hub import snapshot_download
        # Pinned snapshot loaded from its local folder: no Hub request at load time (transformers 5 otherwise
        # starts a background safetensors-conversion request for .bin weights). The config has no model_type,
        # and the repo ships only vocab.txt (uncased), so the BERT classes are named explicitly.
        local = snapshot_download(name, revision=MODEL_REVISION, allow_patterns=["config.json", "vocab.txt",
                                                                                 "pytorch_model.bin"])
        self.tok = BertTokenizerFast.from_pretrained(local, do_lower_case=True)
        self.model = BertForSequenceClassification.from_pretrained(local, use_safetensors=False).to(self.dev).eval()
        if half and self.dev != "cpu":
            self.model = self.model.half()
        lab = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.pos, self.neg = lab["positive"], lab["negative"]
        self.batch, self.max_length = batch, max_length

    def labels(self, sents: list[str]) -> np.ndarray:
        """Labels in input order; sentences are batched by length to limit padding."""
        order = np.argsort([len(s) for s in sents])
        lab = np.empty(len(sents), int)
        with self.torch.no_grad():
            for i in range(0, len(sents), self.batch):
                idx = order[i:i + self.batch]
                enc = self.tok([sents[j] for j in idx], padding=True, truncation=True, max_length=self.max_length,
                               return_tensors="pt").to(self.dev)
                lab[idx] = self.model(**enc).logits.argmax(-1).cpu().numpy()
        return lab

    def tone(self, s: str) -> dict:
        ss = sentences(s)
        lab = self.labels(ss) if ss else np.array([], int)
        n = len(lab)
        p, q = int((lab == self.pos).sum()), int((lab == self.neg).sum())
        return {"n_sent": n, "n_pos_sent": p, "n_neg_sent": q, "finbert_tone": (p - q) / n if n else np.nan}


def dictionary_tone(s: str, D: dict) -> dict:
    n, pc, nc, _, _ = tx.counts(s, D)
    return {"mdna_words": n, "lm_tone": (pc - nc) / n if n else np.nan}


def score(sample: pd.DataFrame, mdna_dir: Path, out_csv: Path, model_name: str, D: dict) -> pd.DataFrame:
    """FinBERT and dictionary tone of each chosen filing's MD&A; resumable (rows already in out_csv are kept)."""
    done = pd.read_csv(out_csv, dtype={"acc": str}) if out_csv.exists() else pd.DataFrame(columns=["acc"])
    todo = [a for a in sample.loc[sample["chosen"], "acc"] if a not in set(done["acc"])]
    if todo:
        fb = FinBert(model_name)
        rows = []
        for k, a in enumerate(todo):
            p = mdna_dir / f"{a}.txt.gz"
            if p.exists():
                with gzip.open(p, "rt", encoding="utf-8") as fh:
                    s = fh.read()
                rows.append({"acc": a, **fb.tone(s), **dictionary_tone(s, D)})
            if (k + 1) % 500 == 0 or k + 1 == len(todo):
                done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
                done.to_csv(out_csv, index=False)
                rows = []
                log.info("FinBERT scored %d of %d", k + 1, len(todo))
    return done
