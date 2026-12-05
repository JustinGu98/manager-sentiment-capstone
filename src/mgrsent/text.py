"""Word counts from the SRAF cleaned (Stage One) 10-X texts: whole filing, main document without exhibits, MD&A.

The Stage One parse removes markup, ASCII-encoded objects and tables but keeps exhibits, wrapped in <EX-##> tags
(SRAF documentation, 2022). The paper removes exhibits (p. 129), so the "main" count drops every <EX-...> block.
Tokens are words of at least two letters, hyphenated words kept whole; a word is a token in the LM Master
Dictionary (as SRAF's N_Words; our whole-filing counts are within about 0.3% of SRAF's). Positive and
negative counts use the current lists and the 2011-vintage lists (words flagged 2009 or 2011, plus words that
were removed in 2020 and so were on the earlier lists).
"""
from __future__ import annotations

import logging
import re
import zipfile
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

TOKEN = re.compile(r"\b[A-Za-z][A-Za-z\-']*[A-Za-z]\b")   # hyphenated words are one token, as in SRAF
HEADER = re.compile(r"<Header>.*?</Header>", re.S | re.I)
EXHIBIT = re.compile(r"<EX-[^>]*>.*?</EX-[^>]*>", re.S | re.I)
SEP = r"\s*[\.\:\-–—]?\s*"
MDA = r"management\W{0,3}s?\s+discussion\s+and\s+analysis"
PAT = {
    "k_start": re.compile(r"item\s*7" + SEP + MDA, re.I),
    "k_end": re.compile(r"item\s*7a" + SEP + r"quantitative|item\s*8" + SEP + r"(consolidated\s+)?financial\s+statements", re.I),
    "q_start": re.compile(r"item\s*2" + SEP + MDA, re.I),
    "q_end": re.compile(r"item\s*3" + SEP + r"quantitative|item\s*4" + SEP + r"(controls|submission)|part\s+ii\b", re.I),
    "f_start": re.compile(MDA + r"\s+of\s+(financial\s+condition|results)", re.I),
    "f_end": re.compile(r"quantitative\s+and\s+qualitative\s+disclosures?\s+about\s+market\s+risk|financial\s+statements"
                        r"\s+and\s+supplementary\s+data|report\s+of\s+independent\s+(registered\s+public\s+)?"
                        r"(accounting\s+firm|auditors)", re.I),
}
FNAME = re.compile(r"(\d{8})_([^_]+)_edgar_data_(\d+)_([0-9]{10}-[0-9]{2}-[0-9]{6})")

_D: dict = {}


def load_dictionary(path: Path) -> dict[str, frozenset]:
    d = pd.read_csv(path, usecols=["Word", "Negative", "Positive"], keep_default_na=False)
    w = d["Word"].astype(str).str.upper()
    cur = lambda c: frozenset(w[d[c] > 0])
    old = lambda c: frozenset(w[d[c].isin([2009, 2011, -2020])])
    return {"words": frozenset(w), "pos_cur": cur("Positive"), "neg_cur": cur("Negative"),
            "pos_11": old("Positive"), "neg_11": old("Negative")}


def counts(text: str, D: dict) -> tuple[int, int, int, int, int]:
    c = Counter(t.upper() for t in TOKEN.findall(text))
    words = D["words"]
    n = sum(v for k, v in c.items() if k in words)
    f = lambda s: sum(c[k] for k in s if k in c)
    return n, f(D["pos_cur"]), f(D["neg_cur"]), f(D["pos_11"]), f(D["neg_11"])


def _longest(text: str, start: re.Pattern, end: re.Pattern) -> str:
    best = ""
    for m in start.finditer(text):
        e = end.search(text, m.end())
        if e is not None and e.start() - m.start() > len(best):
            best = text[m.start():e.start()]
    return best


def mdna(main: str, whole: str, annual: bool, D: dict, min_words: int) -> str | None:
    """Longest Item 7 (10-K) or Item 2 (10-Q) MD&A section of the main document; if none has at least
    `min_words` dictionary words, the longest MD&A heading-delimited section anywhere in the filing (for
    example an annual report exhibit, EX-13, incorporated by reference)."""
    s = _longest(main, PAT["k_start" if annual else "q_start"], PAT["k_end" if annual else "q_end"])
    if s and counts(s, D)[0] >= min_words:
        return s
    s = _longest(whole, PAT["f_start"], PAT["f_end"])
    if s and counts(s, D)[0] >= min_words:
        return s
    return None


def process_text(raw: str, annual: bool, D: dict, min_words: int) -> dict:
    whole = HEADER.sub(" ", raw)
    main = EXHIBIT.sub(" ", whole)
    out = {}
    for name, txt in (("whole", whole), ("main", main)):
        n, pc, nc, p11, n11 = counts(txt, D)
        out.update({f"{name}_words": n, f"{name}_pos_cur": pc, f"{name}_neg_cur": nc, f"{name}_pos_11": p11,
                    f"{name}_neg_11": n11})
    s = mdna(main, whole, annual, D, min_words)
    n, pc, nc, p11, n11 = counts(s, D) if s else (0, 0, 0, 0, 0)
    out.update({"mdna_found": s is not None, "mdna_words": n, "mdna_pos_cur": pc, "mdna_neg_cur": nc,
                "mdna_pos_11": p11, "mdna_neg_11": n11})
    return out


def _init(dict_path: str):
    _D.update(load_dictionary(Path(dict_path)))


_Z: dict = {}


def _work(args):
    zpath, member, form, min_words, acc, date, cik = args
    if zpath not in _Z:                       # one open archive per worker: the central directory is large
        _Z[zpath] = zipfile.ZipFile(zpath)
    raw = _Z[zpath].read(member).decode("utf-8", errors="ignore")
    annual = "Q" not in form.upper()
    return {"acc": acc, "date": date, "cik": cik, "form": form, **process_text(raw, annual, _D, min_words)}


def process_archive(zpath: Path, dict_path: Path, forms: set[str], first: str, last: str, min_words: int,
                    n_jobs: int = 8) -> pd.DataFrame:
    """Counts for every member whose form is in `forms` and whose filing date lies in [first, last] (YYYYMMDD)."""
    with zipfile.ZipFile(zpath) as z:
        names = z.namelist()
    jobs = []
    for nm in names:
        m = FNAME.search(nm)
        if not m:
            continue
        date, form, cik, acc = m.groups()
        if form in forms and first <= date <= last:
            jobs.append((str(zpath), nm, form, min_words, acc, date, int(cik)))
    log.info("%s: %d of %d members selected", zpath.name, len(jobs), len(names))
    with Pool(n_jobs, initializer=_init, initargs=(str(dict_path),)) as p:
        rows = list(p.imap_unordered(_work, jobs, chunksize=64))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- build and load the per-archive count files
ARCHIVES = ["1993-2000", "2001-2005", "2006-2010", "2011-2015", "2016-2020", "2021", "2022", "2023", "2024", "2025"]
FIDELITY_ARCHIVES = ["2001-2005", "2006-2010", "2011-2015", "2016-2020"]   # 2002:09-2017:12 is all Phase 1 needs


def _range(cfg: dict) -> tuple[str, str]:
    return tuple(cfg["phase2"]["text_range"])


def count_path(sraf: Path, years: str, cfg: dict) -> Path:
    first, last = _range(cfg)
    return sraf / "derived" / f"text_counts_{years}_{first}_{last}.csv.gz"


def build(sraf: Path, years: str, cfg: dict, n_jobs: int = 8) -> Path | None:
    z = sraf / "cleaned" / f"10-X_C_{years}.zip"
    out = count_path(sraf, years, cfg)
    if out.exists():
        return out
    if not z.exists():
        from .data import DataError, SRAF_PAGE
        raise DataError(f"Missing raw file {z.name}: expected at data/raw/sraf/cleaned/{z.name}; download it from "
                        f"the SRAF page {SRAF_PAGE} (URL and checksum in data/raw/manifest.json and README, "
                        "'Data setup').")
    out.parent.mkdir(parents=True, exist_ok=True)
    first, last = _range(cfg)
    df = process_archive(z, sraf / "Loughran-McDonald_MasterDictionary_1993-2025.csv", set(cfg["data"]["forms"]),
                         first, last, cfg["fidelity_variants"]["mdna_min_words"], n_jobs)
    df.sort_values(["acc", "cik"]).to_csv(out, index=False, compression={"method": "gzip", "mtime": 0})   # deterministic bytes
    log.info("%s: %d filings -> %s", years, len(df), out.name)
    return out


def load_counts(sraf: Path, cfg: dict, archives: list[str] | None = None) -> pd.DataFrame | None:
    """Counts of the given archives (built from the archives when missing; a missing archive raises DataError)."""
    paths = [build(sraf, y, cfg) for y in (archives or ARCHIVES)]
    if any(p is None for p in paths):
        log.warning("Text counts incomplete: not all SRAF cleaned archives are available")
        return None
    return pd.concat([pd.read_csv(p, dtype={"acc": str}) for p in paths], ignore_index=True)


def read_members(zpath: Path, accs: set[str]) -> dict[str, tuple[str, str]]:
    """Raw Stage One text and form of the members whose accession number is in `accs` (first copy only)."""
    out = {}
    with zipfile.ZipFile(zpath) as z:
        for nm in z.namelist():
            m = FNAME.search(nm)
            if m and m.group(4) in accs and m.group(4) not in out:
                out[m.group(4)] = (z.read(nm).decode("utf-8", errors="ignore"), m.group(2))
    return out
