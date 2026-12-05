"""Download, cache and parse every raw input.

Raw files live in data/raw/ and are listed in data/raw/manifest.json (URL, download date, size, SHA-256).
Every run checks every raw file against the manifest and stops with a DataError naming the file, its folder and
where to get it if a file is missing or its checksum differs (README, "Data setup"). Files in SOURCES download
automatically; the SRAF cleaned archives and the LM Master Dictionary are manual downloads. Derived word counts are
rebuilt when missing and must match the manifest when present; reference documents marked "required": false
(the authors' update note) are not used by the code and are checked only when present. Use --refresh to re-download the automatic sources
and record their new checksums (a new data vintage changes results).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import logging
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)
# Browser-like agent for university and Google Drive downloads. SEC EDGAR is never queried with this agent.
UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/130 Safari/537.36"}
KF = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
GDRIVE = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"

SOURCES = {  # key: (file in data/raw, url)
    "ff48": ("48_Industry_Portfolios_CSV.zip", KF + "48_Industry_Portfolios_CSV.zip"),
    "ff3": ("F-F_Research_Data_Factors_CSV.zip", KF + "F-F_Research_Data_Factors_CSV.zip"),
    "ff5": ("F-F_Research_Data_5_Factors_2x3_CSV.zip", KF + "F-F_Research_Data_5_Factors_2x3_CSV.zip"),
    "umd": ("F-F_Momentum_Factor_CSV.zip", KF + "F-F_Momentum_Factor_CSV.zip"),
    "sic48": ("Siccodes48.zip", KF + "Siccodes48.zip"),
    "goyal_welch": ("goyal_welch_predictors_2025.xlsx", GDRIVE.format("1qwpl2R_DNujpU5YUkk8lacP1tTeMb9iJ")),
    "baker_wurgler": ("baker_wurgler_SENTIMENT.xlsx", "https://pages.stern.nyu.edu/~jwurgler/data/SENTIMENT.xlsx"),
    "hjtz_pls": ("PLS_Sentiment_indices.xlsx", "https://guofuzhou.github.io/PLS_Sentiment_indices.xlsx"),
    "jlmz_index": ("JLMZ_MS_Index2017.xlsx", "https://guofuzhou.github.io/JLMZ_MS_Index2017.xlsx"),
    "sraf_10x": ("sraf/Loughran-McDonald_10X_Summaries_1993-2025.csv", GDRIVE.format("1nNoON97aL_6e9jZYZ38lUs-EO4kuMiCj")),
}

FF48_NAMES = ["Agric", "Food", "Soda", "Beer", "Smoke", "Toys", "Fun", "Books", "Hshld", "Clths", "Hlth", "MedEq",
              "Drugs", "Chems", "Rubbr", "Txtls", "BldMt", "Cnstr", "Steel", "FabPr", "Mach", "ElcEq", "Autos", "Aero",
              "Ships", "Guns", "Gold", "Mines", "Coal", "Oil", "Util", "Telcm", "PerSv", "BusSv", "Comps", "Chips",
              "LabEq", "Paper", "Boxes", "Trans", "Whlsl", "Rtail", "Meals", "Banks", "Insur", "RlEst", "Fin", "Other"]


# ---------------------------------------------------------------- caching
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


SRAF_PAGE = "https://sraf.nd.edu/sec-edgar-data/"
BIG = 100 * 2 ** 20          # files above this size are re-hashed only when their size or mtime changes
VERIFIED = ".verified.json"  # in data/raw/ (gitignored): size, mtime and SHA-256 of large files already checked


class DataError(RuntimeError):
    """A raw input is missing or differs from data/raw/manifest.json."""


def _source(entry: dict) -> str:
    url = entry["url"]
    if url.startswith("derived"):
        return "rebuild it with scripts/build_text_counts.py (delete the file first)"
    if entry["file"].startswith("sraf/") and "drive." in url:
        return f"download it from {url} (SRAF page: {SRAF_PAGE})"
    return f"download it from {url}"


def _hash_cached(path: Path, cache: dict) -> str:
    st = path.stat()
    c = cache.get(str(path))
    if st.st_size > BIG and c and c["bytes"] == st.st_size and c["mtime_ns"] == st.st_mtime_ns:
        return c["sha256"]
    h = sha256(path)
    if st.st_size > BIG:
        cache[str(path)] = {"bytes": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": h}
    return h


def check_file(raw_dir: Path, key: str, entry: dict, cache: dict, required: bool = True):
    """Raise DataError if the manifest file `key` is missing (when required) or differs from the manifest."""
    path = raw_dir / entry["file"]
    where = f"data/raw/{entry['file']}"
    if not path.exists():
        if required:
            raise DataError(f"Missing raw file {path.name}: expected at {where}; {_source(entry)}, "
                            f"{entry['bytes']:,} bytes, SHA-256 {entry['sha256']} (README, 'Data setup').")
        return
    if path.stat().st_size != entry["bytes"] or _hash_cached(path, cache) != entry["sha256"]:
        raise DataError(f"Checksum of {where} differs from data/raw/manifest.json (recorded {entry['downloaded']}, "
                        f"{entry['bytes']:,} bytes, SHA-256 {entry['sha256']}); {_source(entry)}. "
                        "A different vintage changes the results.")


class Manifest:
    def __init__(self, raw_dir: Path):
        self.path = raw_dir / "manifest.json"
        self.d = json.loads(self.path.read_text()) if self.path.exists() else {}

    def record(self, key: str, path: Path, url: str):
        note = self.d.get(key, {}).get("note")
        self.d[key] = {"file": str(path.relative_to(self.path.parent)), "url": url,
                       "downloaded": dt.date.today().isoformat(), "bytes": path.stat().st_size,
                       "sha256": sha256(path), **({"note": note} if note else {})}
        self.path.write_text(json.dumps(self.d, indent=2, sort_keys=True) + "\n")


def download_all(raw_dir: Path, refresh: bool = False) -> dict[str, bool]:
    """Fetch the automatic sources that are missing (all of them with refresh), then check every raw file in the
    manifest: a missing or changed file raises DataError. Derived word counts are checked only when present
    (run_all rebuilds missing ones). Returns {key: True} for every file checked."""
    man = Manifest(raw_dir)
    cache_path = raw_dir / VERIFIED
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    for key, (fname, url) in SOURCES.items():
        path = raw_dir / fname
        if refresh or not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            log.info("Downloading %s", url)
            try:
                with urlopen(Request(url, headers=UA), timeout=600) as r:
                    path.write_bytes(r.read())
            except OSError as e:
                raise DataError(f"Download of {fname} failed ({e}); download it from {url} and save it as "
                                f"data/raw/{fname} (README, 'Data setup').") from e
            if refresh or key not in man.d:
                man.record(key, path, url)
    status = {}
    for key, entry in sorted(man.d.items()):
        # derived counts are rebuilt when missing; reference documents ("required": false) are not used by the code
        required = not entry["url"].startswith("derived") and entry.get("required", True)
        check_file(raw_dir, key, entry, cache, required=required)
        status[key] = True
    cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True) + "\n")
    return status


# ---------------------------------------------------------------- Ken French
def _kf_csv(zpath: Path) -> list[str]:
    with zipfile.ZipFile(zpath) as z:
        name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        return z.read(name).decode("latin-1").splitlines()


def _kf_monthly_block(lines: list[str], start_marker: str | None = None) -> pd.DataFrame:
    """First block of YYYYMM rows after the header line (optionally after a marker line)."""
    i0 = 0
    if start_marker:
        i0 = next(i for i, l in enumerate(lines) if start_marker in l)
    hdr = next(i for i in range(i0, len(lines)) if lines[i].lstrip().startswith(","))
    rows = []
    for l in lines[hdr + 1:]:
        c = l.split(",")
        if len(c[0].strip()) != 6 or not c[0].strip().isdigit():
            break
        rows.append(c)
    cols = [c.strip() for c in lines[hdr].split(",")[1:]]
    df = pd.DataFrame([[float(v) for v in r[1:]] for r in rows], columns=cols,
                      index=pd.PeriodIndex([r[0].strip() for r in rows], freq="M"))
    return df.replace([-99.99, -999.0], np.nan)


def load_ff48(raw_dir: Path) -> pd.DataFrame:
    """Value-weighted monthly returns (%) of the 48 industries, columns 1..48."""
    df = _kf_monthly_block(_kf_csv(raw_dir / SOURCES["ff48"][0]), "Average Value Weighted Returns -- Monthly")
    assert list(df.columns) == FF48_NAMES
    df.columns = range(1, 49)
    return df


def load_factors(raw_dir: Path) -> pd.DataFrame:
    """Monthly Mkt-RF, SMB, HML, RF (FF3), RMW, CMA (FF5) and Mom (%)."""
    f3 = _kf_monthly_block(_kf_csv(raw_dir / SOURCES["ff3"][0]))
    f5 = _kf_monthly_block(_kf_csv(raw_dir / SOURCES["ff5"][0]))
    mom = _kf_monthly_block(_kf_csv(raw_dir / SOURCES["umd"][0]))
    out = f3.join(f5[["RMW", "CMA"]], how="left").join(mom.rename(columns={mom.columns[0]: "Mom"})[["Mom"]], how="left")
    return out


# ---------------------------------------------------------------- Goyal and Welch
def load_goyal(raw_dir: Path) -> pd.DataFrame:
    """Monthly market excess return (S&P 500 incl. dividends, %), risk-free rate (%) and the 14 predictors
    defined as in Goyal and Welch (2008) and the paper (Section 2.2). INFL is lagged one extra month here,
    so that, like every predictor, its value at t is known at the end of t."""
    g = pd.read_excel(raw_dir / SOURCES["goyal_welch"][0], sheet_name="Monthly")
    g.index = pd.PeriodIndex(g["yyyymm"].astype(int).astype(str), freq="M")
    out = pd.DataFrame(index=g.index)
    out["mkt_sp"] = 100 * (g["CRSP_SPvw"] - g["Rfree"])
    out["rf_gw"] = 100 * g["Rfree"]
    out["dp"] = np.log(g["D12"]) - np.log(g["Index"])
    out["dy"] = np.log(g["D12"]) - np.log(g["Index"].shift(1))
    out["ep"] = np.log(g["E12"]) - np.log(g["Index"])
    out["de"] = np.log(g["D12"]) - np.log(g["E12"])
    out["svar"] = g["svar"]
    out["bm"] = g["b/m"]
    out["ntis"] = g["ntis"]
    out["tbl"] = g["tbl"]
    out["lty"] = g["lty"]
    out["ltr"] = g["ltr"]
    out["tms"] = g["lty"] - g["tbl"]
    out["dfy"] = g["BAA"] - g["AAA"]
    out["dfr"] = g["corpr"] - g["ltr"]
    out["infl"] = g["infl"].shift(1)
    return out


# ---------------------------------------------------------------- sentiment benchmarks
def load_bw(raw_dir: Path) -> pd.DataFrame:
    b = pd.read_excel(raw_dir / SOURCES["baker_wurgler"][0], sheet_name="DATA")
    b.index = pd.PeriodIndex(b["yearmo"].astype(int).astype(str), freq="M")
    return b[["SENT", "SENT_ORTH", "recess"]].rename(columns={"SENT": "bw", "SENT_ORTH": "bw_orth"})


def load_pls(raw_dir: Path) -> pd.Series:
    p = pd.read_excel(raw_dir / SOURCES["hjtz_pls"][0])
    p.index = pd.PeriodIndex(p["yyyymm"].astype(int).astype(str), freq="M")
    return p["PLS_SENT"].rename("hjtz")


def load_jlmz(raw_dir: Path) -> pd.Series:
    """The authors' published (2019 update) manager sentiment index, 2003:01 to 2017:12."""
    j = pd.read_excel(raw_dir / SOURCES["jlmz_index"][0])
    j.index = pd.PeriodIndex(j.iloc[:, 0].astype(str), freq="M")
    return j.iloc[:, 1].astype(float).rename("jlmz")


# ---------------------------------------------------------------- SRAF filings
def load_filings(raw_dir: Path, forms: list[str], cache: Path | None = None) -> pd.DataFrame:
    """Original 10-K/10-Q filings (form types in `forms`) from the SRAF 10X Summaries, one row per accession
    number (co-registrant duplicates dropped), N_Words > 0. Columns: cik, acc, ym (filing month), date, form, ffind,
    sic, n_words, n_pos, n_neg, is_10k."""
    src = raw_dir / SOURCES["sraf_10x"][0]
    key = hashlib.sha256((sha256(src) + "|".join(forms) + "|v2").encode()).hexdigest()[:16]
    if cache is not None:
        cp = cache / f"filings_{key}.pkl"
        if cp.exists():
            return pd.read_pickle(cp)
    use = ["CIK", "FILING_DATE", "ACC_NUM", "FORM_TYPE", "SIC", "FFInd", "N_Words", "N_Negative", "N_Positive"]
    df = pd.read_csv(src, usecols=use, dtype={"ACC_NUM": str, "FORM_TYPE": str})
    df = df[df["FORM_TYPE"].isin(forms) & (df["N_Words"] > 0)]
    df = df.sort_values(["FILING_DATE", "ACC_NUM", "CIK"]).drop_duplicates("ACC_NUM", keep="first")
    date = pd.to_datetime(df["FILING_DATE"].astype(str), format="%Y%m%d")
    out = pd.DataFrame({"cik": df["CIK"].values, "acc": df["ACC_NUM"].values, "date": date.values, "ym": date.dt.to_period("M").values,
                        "form": df["FORM_TYPE"].values, "ffind": df["FFInd"].values, "sic": df["SIC"].values,
                        "n_words": df["N_Words"].values, "n_pos": df["N_Positive"].values,
                        "n_neg": df["N_Negative"].values})
    out["is_10k"] = ~out["form"].str.contains("Q")
    out = out.reset_index(drop=True)
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        out.to_pickle(cp)
    return out
