"""Phase 2.3: language-model tone of MD&A (approved Phase 0 decision 7).

Sample: 30 filings per month, 1997:01-2025:12, FF48 ex financials and utilities, 10-K and 10-Q forms in
proportion to the month's filings; candidates are pre-drawn in a fixed random order (seed) and a filing whose
MD&A cannot be extracted is replaced by the next candidate of the same month and form family.
Text: the filing's full submission from EDGAR (declared User-Agent from the gitignored .env, at most
`sec_rate_per_s` requests per second), main document only, tables removed, MD&A by the same rules as text.py.
Tone: sentence labels from FinBERT-tone; document tone = (positive - negative sentences) / sentences; the LM
dictionary tone of the same MD&A text is stored alongside for the like-for-like comparison.
"""
from __future__ import annotations

import gzip
import html
import logging
import os
import re
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from . import text as tx

log = logging.getLogger(__name__)
DOC = re.compile(r"<DOCUMENT>(.*?)</DOCUMENT>", re.S | re.I)
TYPE = re.compile(r"<TYPE>\s*([^\s<]+)", re.I)
TABLE = re.compile(r"<table.*?</table>", re.S | re.I)
TAG = re.compile(r"<[^>]+>")
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\"'])")


# ---------------------------------------------------------------- sample
def draw_sample(filings: pd.DataFrame, cfg: dict, seed: int) -> pd.DataFrame:
    """Candidate list: per month and form family, every eligible filing in a fixed random order (`rank`), with
    the family's quota (30 split by the month's 10-K share, largest remainder)."""
    lm = cfg["lm"]
    f = filings[~filings["ffind"].isin(cfg["data"]["exclude_ffind_market"])]
    f = f[(f["ym"] >= pd.Period(lm["start"], "M")) & (f["ym"] <= pd.Period(lm["end"], "M"))]
    rng = np.random.default_rng(seed)
    out = []
    for ym, g in f.sort_values("acc").groupby("ym"):
        share = g["is_10k"].mean()
        nk = int(round(lm["per_month"] * share))
        for fam, quota in ((True, nk), (False, lm["per_month"] - nk)):
            h = g[g["is_10k"] == fam]
            if h.empty:
                continue
            h = h.iloc[rng.permutation(len(h))].assign(rank=np.arange(len(h)), quota=quota)
            out.append(h[["acc", "cik", "date", "ym", "form", "ffind", "is_10k", "n_words", "n_pos", "n_neg",
                          "rank", "quota"]])
    return pd.concat(out, ignore_index=True)


# ---------------------------------------------------------------- EDGAR
def user_agent(env_path: Path, var: str) -> str:
    """Read the SEC User-Agent from the gitignored .env file (never from code or config, never logged)."""
    if os.environ.get(var):
        return os.environ[var]
    for line in env_path.read_text().splitlines():
        k, _, v = line.partition("=")
        if k.strip() == var:
            return v.strip().strip('"').strip("'")
    raise RuntimeError(f"{var} missing from {env_path}")


class Edgar:
    def __init__(self, ua: str, rate_per_s: float):
        self.ua, self.gap, self.last = ua, 1.0 / rate_per_s, 0.0

    def get(self, url: str, tries: int = 4) -> bytes | None:
        for k in range(tries):
            wait = self.gap - (time.monotonic() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.monotonic()
            try:
                with urlopen(Request(url, headers={"User-Agent": self.ua, "Accept-Encoding": "identity"}),
                             timeout=60) as r:
                    return r.read()
            except HTTPError as e:
                if e.code == 404:
                    return None
                time.sleep(2 ** (k + 1) * (5 if e.code in (403, 429) else 1))
            except URLError:
                time.sleep(2 ** (k + 1))
        return None


def submission_url(cik: int, acc: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{acc}.txt"


def html_to_text(s: str) -> str:
    s = TABLE.sub(" ", s)
    s = re.sub(r"<(br|p|div|tr|li|h\d)[^>]*>", "\n", s, flags=re.I)
    return html.unescape(TAG.sub(" ", s))


def main_and_whole(raw: str, form: str) -> tuple[str, str]:
    """Main document (first <DOCUMENT> of the filing's form type, else the first document) and all documents."""
    docs = DOC.findall(raw) or [raw]
    main = next((d for d in docs if (TYPE.search(d) or [None, ""])[1].upper().startswith(form.upper()[:4])), docs[0])
    return html_to_text(main), " ".join(html_to_text(d) for d in docs)


def extract_mdna(raw: str, form: str, D: dict, min_words: int) -> str | None:
    main, whole = main_and_whole(raw, form)
    return tx.mdna(main, whole, "Q" not in form.upper(), D, min_words)


def collect(sample: pd.DataFrame, out_dir: Path, edgar: Edgar, D: dict, min_words: int) -> pd.DataFrame:
    """Walk candidates in rank order until each month-family quota is met. MD&A text is cached as gzip in
    out_dir (not in git); a rerun reads the cache and makes no request for cached filings."""
    out_dir.mkdir(parents=True, exist_ok=True)
    log_rows = []
    for (ym, fam), g in sample.sort_values("rank").groupby(["ym", "is_10k"], sort=True):
        need = int(g["quota"].iloc[0])
        got = 0
        for _, c in g.iterrows():
            if got >= need:
                break
            p = out_dir / f"{c['acc']}.txt.gz"
            miss = out_dir / f"{c['acc']}.none"
            if p.exists():
                ok = True
            elif miss.exists():
                ok = False
            else:
                raw = edgar.get(submission_url(c["cik"], c["acc"]))
                s = extract_mdna(raw.decode("utf-8", "ignore"), c["form"], D, min_words) if raw else None
                ok = s is not None
                if ok:
                    with gzip.open(p, "wt", encoding="utf-8") as fh:
                        fh.write(s)
                else:
                    miss.write_text("no MD&A" if raw else "download failed")
            log_rows.append({"acc": c["acc"], "ym": ym, "is_10k": fam, "rank": c["rank"], "ok": ok})
            got += ok
    return pd.DataFrame(log_rows)


# ---------------------------------------------------------------- tone
def sentences(s: str, min_words: int = 5) -> list[str]:
    s = re.sub(r"\s+", " ", s)
    return [x.strip() for x in SENT.split(s) if len(x.split()) >= min_words and re.search(r"[a-z]", x)]


class FinBert:
    def __init__(self, name: str, device: str | None = None, batch: int = 64):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.dev = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(self.dev).eval()
        lab = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.pos, self.neg = lab["positive"], lab["negative"]
        self.batch = batch

    def labels(self, sents: list[str]) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for i in range(0, len(sents), self.batch):
                enc = self.tok(sents[i:i + self.batch], padding=True, truncation=True, max_length=256,
                               return_tensors="pt").to(self.dev)
                out.append(self.model(**enc).logits.argmax(-1).cpu().numpy())
        return np.concatenate(out) if out else np.array([], int)

    def tone(self, s: str) -> dict:
        ss = sentences(s)
        lab = self.labels(ss)
        n = len(lab)
        p, q = int((lab == self.pos).sum()), int((lab == self.neg).sum())
        return {"n_sent": n, "n_pos_sent": p, "n_neg_sent": q, "finbert_tone": (p - q) / n if n else np.nan}


def dictionary_tone(s: str, D: dict) -> dict:
    n, pc, nc, _, _ = tx.counts(s, D)
    return {"mdna_words": n, "lm_tone": (pc - nc) / n if n else np.nan}
