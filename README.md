# Manager Sentiment and Stock Returns: replication, long sample, industry panel and language models

Type B capstone, AI for Finance (Prof. Josep Gisbert), Master in Finance, IE Business School.

**Does manager sentiment, measured from the textual tone of corporate filings, predict stock returns out of sample,
at the market level and across the 48 Fama-French industries, over a sample more than twice as long as that of
Jiang, Lee, Martin and Zhou (2019, JFE 132(1)), and do language models measure manager tone better than the
paper's dictionary approach?**

## Plan and status

| Phase | Content | Status |
|---|---|---|
| 0 | Paper design, data feasibility, power, criteria (`docs/phase0_paper_and_data.md`) | Done, approved 2026-12-04; criteria pre-registered in commit 479693e |
| 1 | Faithful replication over 2003-2014: authors' published index first, then our filings-only index; fidelity and deviations tables | Done, approved 2026-12-04. The authors' index reproduces the paper's out-of-sample result; fidelity criterion (c) not met, also not in the post hoc rerun with the variant chosen by correlation |
| 2 | Long sample (1997-2025), 43-industry panel (financial and utility SICs excluded), ML forecast combinations, FinBERT tone index | Done, approved 2026-12-05. Criteria (a) and (b) not met (`results/criteria.json`) |
| 3 | Market timing, industry rotation, subperiods, robustness; post hoc constant-weight diagnostic and post hoc test of the authors' index over 2015-2017 | Done, approved 2026-12-05 |
| 4 | LaTeX manuscript (`manuscript/main.tex`, `main.pdf`); body word count with `scripts/wordcount.sh` | Complete: review fixes applied 2026-12-05; from-scratch reproducibility gate passed (`results/reproducibility_check.csv`); not pushed |

## Data

| Source | Use | In git |
|---|---|---|
| SRAF Loughran-McDonald 10X Summaries 1993-2025 (Notre Dame) | Firm tone of 10-K/10-Q filings | **No** (`data/raw/sraf/`, academic non-commercial terms, 197 MB) |
| Ken French: 48 industries (VW), FF3, FF5, momentum, SIC definitions | Returns and factors | Yes |
| Goyal and Welch predictors (2025 update) | Market return (S&P 500) and 14 predictors | Yes |
| Baker and Wurgler sentiment; Huang, Jiang, Tu and Zhou aligned sentiment | Benchmarks | Yes |
| Authors' manager sentiment index 2003-2017 (Guofu Zhou's site) | Fidelity benchmark | Yes |
| Authors' update note, 25 October 2019 (https://guofuzhou.github.io/JLMZ_update.pdf) | Source of the update-note numbers transcribed in `src/mgrsent/paper.py`; not read by the code | **No** (download from the URL if needed) |
| SRAF cleaned 10-X texts (Stage One parse), all ten archives 1993-2025, and the LM Master Dictionary 1993-2025 | Word counts by section; MD&A text of the FinBERT sample (`data/raw/sraf/mdna/`); FinBERT scores (`data/raw/sraf/derived/`) | **No** (`data/raw/sraf/`, academic non-commercial terms, about 55 GB) |

Every file is listed in `data/raw/manifest.json` with URL, download date, size and SHA-256. See "Data setup" below
for where each file goes and how to get it.

## Data setup

Every raw file, where it goes, where it comes from and its checksum (from `data/raw/manifest.json`). Each run
checks every file against the manifest and stops with an error naming the file, its folder and its source if a
file is missing or differs (`data.DataError`); large files are re-hashed only when their size or modification
time changes (`data/raw/.verified.json`, not in git).

* **Automatic**: `run_all.py` downloads the file if it is missing. Nine are in git; the SRAF 10X Summaries
  (`data/raw/sraf/`) are not.
* **Manual**: download from the Software Repository for Accounting and Finance, https://sraf.nd.edu/sec-edgar-data/
  (Stage One cleaned 10-X files, folder `10-X_C_Zip`, and the Loughran-McDonald Master Dictionary 1993-2025), and
  save under exactly the name shown. The links are the Google Drive files the SRAF page pointed to on the download
  date; if a link has moved, take the file from the SRAF page and check its SHA-256. SRAF data are for academic,
  non-commercial use and are not in git.
* **Reference**: the authors' update note is not in git and not used by the code; it is checked only if present.
* **Derived**: built from the cleaned archives by `scripts/build_text_counts.py` (or by `run_all.py` on demand);
  a present file must match its checksum.

| File | Type | Source | Bytes | SHA-256 |
|---|---|---|---:|---|
| `data/raw/48_Industry_Portfolios_CSV.zip` | automatic | [link](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/48_Industry_Portfolios_CSV.zip) | 481,583 | `9d0b1f5a4386d7100e657ddd62ac859463f647b5af7dda4824eae5dffd2f4ed0` |
| `data/raw/F-F_Momentum_Factor_CSV.zip` | automatic | [link](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip) | 5,603 | `27ed60e5b2caa9ea334a261cddfa864a9926f6bf45e9677c95dfd835c5abb315` |
| `data/raw/F-F_Research_Data_5_Factors_2x3_CSV.zip` | automatic | [link](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip) | 11,971 | `17d7a575e71d6764a70ddec3f8d887756c0eebf3a60f64d6ba95d2adde3fed26` |
| `data/raw/F-F_Research_Data_Factors_CSV.zip` | automatic | [link](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip) | 13,078 | `b03d39e4bb253dda0f14893db3b78e64b40b8d6549a0fc0fd4111dae84c98618` |
| `data/raw/JLMZ_MS_Index2017.xlsx` | automatic | [link](https://guofuzhou.github.io/JLMZ_MS_Index2017.xlsx) | 8,496 | `0479b2671448b4bf7670226cfb8708d391375ed58ef3ffb72829b121236cd34d` |
| `data/raw/JLMZ_update.pdf` | reference, not in git | [link](https://guofuzhou.github.io/JLMZ_update.pdf) | 96,224 | `7c22307e53fd952232bba338facba2a02d826590ed328d395816c165da31fb6f` |
| `data/raw/PLS_Sentiment_indices.xlsx` | automatic | [link](https://guofuzhou.github.io/PLS_Sentiment_indices.xlsx) | 38,309 | `4d6c73b7e920c74318cfff7428cd56ec200d202b2eb1cc7dc3736555e30e230f` |
| `data/raw/Siccodes48.zip` | automatic | [link](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Siccodes48.zip) | 9,551 | `f37edffc024fe7b91b794dd933244430da2de212df2549dc448c0dfcca45d740` |
| `data/raw/baker_wurgler_SENTIMENT.xlsx` | automatic | [link](https://pages.stern.nyu.edu/~jwurgler/data/SENTIMENT.xlsx) | 130,146 | `3580398aaba6b72ad988844416c7b0ac9caca24fd2ab1d9149a983ec63b9f7a2` |
| `data/raw/goyal_welch_predictors_2025.xlsx` | automatic | [link](https://drive.usercontent.google.com/download?id=1qwpl2R_DNujpU5YUkk8lacP1tTeMb9iJ&export=download&confirm=t) | 485,064 | `8d210b779442a5a9206702060aac67c1de4283186c0f167ebdb4488d149be872` |
| `data/raw/sraf/Loughran-McDonald_10X_Summaries_1993-2025.csv` | automatic | [link](https://drive.usercontent.google.com/download?id=1nNoON97aL_6e9jZYZ38lUs-EO4kuMiCj&export=download&confirm=t) | 196,768,524 | `a3e847b450a2842fd7ee4e1f24025256f68721d32052879d51cb5e1bdd92878f` |
| `data/raw/sraf/Loughran-McDonald_MasterDictionary_1993-2025.csv` | **manual** | [link](https://drive.usercontent.google.com/download?id=1iq2RUf8qGFEAk1g8wQntP3habOnR3fXF&export=download&confirm=t) | 9,093,460 | `e2d1328682bab7d2187684fb9f5420bb730401c9eefc00daf835edd203f4859d` |
| `data/raw/sraf/cleaned/10-X_C_1993-2000.zip` | **manual** | [link](https://drive.usercontent.google.com/download?id=1CLET39VK4DjyGmKUz9_I1E9BUD2GOLUG&export=download&confirm=t) | 9,054,727,765 | `a7579d67d57489c1127b442647d04ff95c637a51011c9f951ec9fcb26c958f1e` |
| `data/raw/sraf/cleaned/10-X_C_2001-2005.zip` | **manual** | [link](https://drive.usercontent.google.com/download?id=1BSwZNH0Y7zG8MX_IkEZcEwH_YqIRnST_&export=download&confirm=t) | 9,937,949,309 | `23d8f0ce7897f6e83ad028e00ca1c1c93cafd9e9606d3508a17527b3cb6bccdc` |
| `data/raw/sraf/cleaned/10-X_C_2006-2010.zip` | **manual** | [link](https://drive.usercontent.google.com/download?id=1BUdCswGeK4ccwcD5MJhO5gXB-dXJrBEZ&export=download&confirm=t) | 10,562,278,569 | `1cbd6f7dd7092b891d52acedd8faca083ba50066dd5edb81b7c1b6239a79e700` |
| `data/raw/sraf/cleaned/10-X_C_2011-2015.zip` | **manual** | [link](https://drive.usercontent.google.com/download?id=1CML4fgqQuF3Q4b_wjdJ7odtwJFNVfiB7&export=download&confirm=t) | 9,132,695,157 | `80d47d36c0566b7e241f3ef670493d3da2fb59dd382f6dd6c02656d3149965b6` |
| `data/raw/sraf/cleaned/10-X_C_2016-2020.zip` | **manual** | [link](https://drive.usercontent.google.com/download?id=1BvlAoRE3Ls53c515s4Fv8scUFoyc14C8&export=download&confirm=t) | 8,333,359,347 | `36412557c31310724feb065d2f0515b77ea3bbd74bb25f5d6d94dcaf31610da3` |
| `data/raw/sraf/cleaned/10-X_C_2021.zip` | **manual** | [link](https://drive.usercontent.google.com/download?id=1BvzAcK9RF6F5CVrOKt15yuSR5reXTL49&export=download&confirm=t) | 1,689,814,361 | `22e3a377f0ccdf10385ecf492ebd1a11aeeecebcb1bcf46fad995174749276f2` |
| `data/raw/sraf/cleaned/10-X_C_2022.zip` | **manual** | [link](https://drive.usercontent.google.com/download?id=1FmTofqj5NIV3rFvHsgxt6yVBjjGpFZpo&export=download&confirm=t) | 1,867,200,969 | `68181e5256d63eb09e505d66c764a0ea89168f19f53adf6c9feb5d7cbafa0a99` |
| `data/raw/sraf/cleaned/10-X_C_2023.zip` | **manual** | [link](https://drive.usercontent.google.com/download?id=1qmSkdYeuuZAcsZ_xMNK2lGK8fgihQQsc&export=download&confirm=t) | 1,779,471,869 | `7a1aa49ce65586c2e1d678895129a124144ca8d4590351dea9b72a99865bd248` |
| `data/raw/sraf/cleaned/10-X_C_2024.zip` | **manual** | [link](https://drive.usercontent.google.com/download?id=1sZTegPkyQhxNI58YLJHvp5CfHmRCPCTh&export=download&confirm=t) | 1,690,174,496 | `0a1a6b11724cbddc9042cd401c34f3166c62f7388935547b16828aca3760aaab` |
| `data/raw/sraf/cleaned/10-X_C_2025.zip` | **manual** | [link](https://drive.usercontent.google.com/download?id=1y2ggcG3uWLbQ4ARtGPkUunftJRZ2DuBK&export=download&confirm=t) | 1,617,110,085 | `4bc36474c7cb7b57ebfc00c1aad3d28d0a56a79805d46046cf4580ee930389d0` |
| `data/raw/sraf/derived/text_counts_1993-2000_19930101_20251231.csv.gz` | derived (rebuilt) | derived: scripts/build_text_counts.py from the SRAF cleaned archive | 7,364,405 | `9e277087f364c90219229c0d39319e439155ac2e045dfad6455317c03b5a32e5` |
| `data/raw/sraf/derived/text_counts_2001-2005_19930101_20251231.csv.gz` | derived (rebuilt) | derived: scripts/build_text_counts.py from the SRAF cleaned archive | 6,883,349 | `a975af43d0aa8a6519480fc45d361c50101b9cff25b735a724e515e06d01c984` |
| `data/raw/sraf/derived/text_counts_2006-2010_19930101_20251231.csv.gz` | derived (rebuilt) | derived: scripts/build_text_counts.py from the SRAF cleaned archive | 6,671,248 | `6d9f19efea86d3006d3f2bf5bd180b872d84d7969f34a8de2810743ab7b4d66b` |
| `data/raw/sraf/derived/text_counts_2011-2015_19930101_20251231.csv.gz` | derived (rebuilt) | derived: scripts/build_text_counts.py from the SRAF cleaned archive | 5,540,604 | `f8e3b1b7d22295ec6495655f1a87ca54ed6334170bb0acdac46fcef5ffe6f363` |
| `data/raw/sraf/derived/text_counts_2016-2020_19930101_20251231.csv.gz` | derived (rebuilt) | derived: scripts/build_text_counts.py from the SRAF cleaned archive | 4,606,258 | `563ead58a1fbd907a87ddbb379a99ef773496bcd3f48b94520529d82d62d47e9` |
| `data/raw/sraf/derived/text_counts_2021_19930101_20251231.csv.gz` | derived (rebuilt) | derived: scripts/build_text_counts.py from the SRAF cleaned archive | 983,610 | `18b422b0f0bf3def055797d359746a70d6dd791eeee9ad76fe345b2be18fb979` |
| `data/raw/sraf/derived/text_counts_2022_19930101_20251231.csv.gz` | derived (rebuilt) | derived: scripts/build_text_counts.py from the SRAF cleaned archive | 1,018,214 | `42314a51de8e16d51e5b765a523a3922965164d91be8ca2b672681f6ee978139` |
| `data/raw/sraf/derived/text_counts_2023_19930101_20251231.csv.gz` | derived (rebuilt) | derived: scripts/build_text_counts.py from the SRAF cleaned archive | 947,570 | `34892b9bff049bbc1e91e3890e4a37daacfdb165feb6fbd8330dcd3910986831` |
| `data/raw/sraf/derived/text_counts_2024_19930101_20251231.csv.gz` | derived (rebuilt) | derived: scripts/build_text_counts.py from the SRAF cleaned archive | 884,632 | `1ab037d0fec8f4f3c4c1e11fad469b6f070fe66c3a14ca689439e5f199b642cb` |
| `data/raw/sraf/derived/text_counts_2025_19930101_20251231.csv.gz` | derived (rebuilt) | derived: scripts/build_text_counts.py from the SRAF cleaned archive | 861,572 | `eea46b66525e9fd9a9979688b1665305696c5fbb488be0de6883220a7ce727c6` |

The FinBERT model (`yiyanghkust/finbert-tone`, 335 MB, pinned revision in `src/mgrsent/lm_tone.py`) is downloaded
once from the Hugging Face Hub. The MD&A texts of the FinBERT sample (`data/raw/sraf/mdna/`) and the FinBERT scores
(`data/raw/sraf/derived/finbert_scores.csv`) are caches rebuilt from the archives.

### Runtime of a fresh run without caches

Measured on an Apple M5 laptop (10 cores, 24 GB, PyTorch on MPS):

| Step | Time |
|---|---|
| Manual SRAF downloads (55.7 GB) | depends on the connection |
| First checksum check of all raw files | about 30 s |
| Word counts, `scripts/build_text_counts.py` (8 processes) | about 70 min: 11 to 13 min per five-year archive (three timed), 1.4 min per single year |
| `run_all.py --phase2` without FinBERT scores (includes MD&A extraction and FinBERT scoring of 10,440 sections, 81 min on MPS in half precision) | about 2 h (one timed run: 1 h 58 min) |
| `run_all.py --phase2` with all caches (filings cache rebuilt) | 34 to 40 min (three timed runs) |

A fresh run therefore takes about 3 h 10 min after the downloads. FinBERT on a CPU instead of MPS is much slower
(not timed). The MD&A extraction was not timed separately from an empty cache.

## Data sources and terms

The files below are included in git only so that the results can be reproduced exactly from a fresh clone; they
are not ours, and the original providers' terms of use apply. Pages: Kenneth R. French Data Library
(https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html), Amit Goyal
(https://sites.google.com/view/agoyal145), Jeffrey Wurgler (https://pages.stern.nyu.edu/~jwurgler/) and Guofu
Zhou (https://guofuzhou.github.io/). `data/raw/manifest.json` is ours.

| File in git | Source URL |
|---|---|
| `data/raw/48_Industry_Portfolios_CSV.zip` | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/48_Industry_Portfolios_CSV.zip |
| `data/raw/F-F_Momentum_Factor_CSV.zip` | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip |
| `data/raw/F-F_Research_Data_5_Factors_2x3_CSV.zip` | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip |
| `data/raw/F-F_Research_Data_Factors_CSV.zip` | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_CSV.zip |
| `data/raw/JLMZ_MS_Index2017.xlsx` | https://guofuzhou.github.io/JLMZ_MS_Index2017.xlsx |
| `data/raw/PLS_Sentiment_indices.xlsx` | https://guofuzhou.github.io/PLS_Sentiment_indices.xlsx |
| `data/raw/Siccodes48.zip` | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/Siccodes48.zip |
| `data/raw/baker_wurgler_SENTIMENT.xlsx` | https://pages.stern.nyu.edu/~jwurgler/data/SENTIMENT.xlsx |
| `data/raw/goyal_welch_predictors_2025.xlsx` | https://drive.usercontent.google.com/download?id=1qwpl2R_DNujpU5YUkk8lacP1tTeMb9iJ&export=download&confirm=t |

Not in git: the SRAF 10X Summaries, cleaned 10-X archives and Master Dictionary (https://sraf.nd.edu/sec-edgar-data/,
academic non-commercial use), files derived from them, and the authors' update note
(https://guofuzhou.github.io/JLMZ_update.pdf). Their terms apply to anyone who downloads them.

## Reproduce

```bash
conda activate storm                  # or: pip install -r requirements.txt
python -m pytest -q tests             # look-ahead and pipeline tests
python scripts/build_text_counts.py   # word counts from the ten SRAF cleaned archives (about 70 min; cached)
python run_all.py --phase2            # Phases 1 to 3: results/ CSVs, tables, figures, numbers.tex (34 to 40 min
                                      # with cached FinBERT scores; about 2 h when the 10,440 MD&A sections are scored)
python run_all.py                     # Phase 1 only; rebuilds the tables, figures and macros of Phases 2 and 3
                                      # from the existing result files
cd manuscript && latexmk -pdf main.tex   # bibliography style plainnat-hyphen.bst: plainnat with plain hyphens in pages
sh scripts/wordcount.sh               # body word count on the rendered PDF (needs pypdf); writes manuscript/bodywords.tex
                                      # (cover-page word count, not itself counted) and rebuilds main.pdf if it changed
python scripts/reproducibility_check.py HEAD 3bb22d4:"pre-correction run"
                                      # after a fresh run: every results file against the committed results and
                                      # against the run before the seasonal-adjustment correction (tolerance 1e-10)
```

No step sends requests to the SEC: the MD&A text comes from the local SRAF archives (decision of 2026-12-04).
FinBERT (`yiyanghkust/finbert-tone`, pinned revision in `src/mgrsent/lm_tone.py`) is downloaded once from the
Hugging Face Hub.

### Corrections after the Phase 3 review (2026-12-05)

* Form-type seasonal adjustment: while the trailing annual-minus-quarterly gap is still undefined (fewer than
  20 annual filings in the window), the code set every filing's tone to NaN, and the pooled mean then counted
  those filings as zeros. Quarterly filings now keep their raw tone and annual filings without a gap are left out,
  as the approved design says. This changes only the three MD&A-sample indices (FinBERT, dictionary, main
  document), whose sample starts in 1997-01, in their first six months; the main market and industry indices,
  and hence criteria (a) and (b), are unchanged: `results/reproducibility_check.csv` compares a from-scratch rerun
  with the run before the correction (commit 3bb22d4), and `criteria.json`, the market and industry index files,
  the panel and the rotation all agree to 1e-10. Test:
  `test_seasonal_adjustment_keeps_quarterly_and_drops_unadjusted_annual`.
* The deviations table lists this correction with before/after values (`results/phase2_lm_correction.csv`,
  computed from the saved document scores with the pre-correction formula, kept only for this purpose).
* Elastic-net convergence is now counted inside the run (fits that stop before the solver tolerance), instead
  of from printed warnings; the settings are unchanged.

### Manuscript review (2026-12-05)

* Post hoc, not pre-registered: the authors' published index over 2015:01 to 2017:12 under the paper-window method
  (`results/phase1_posthoc_post_publication.csv`, Table A5 panel C). 36 months give the test low power.
* The manuscript no longer reads the long-sample failure as decay after publication: the filings index also fails
  within 2008 to 2014, so the design cannot separate decay from measurement error.
* The pre-registration commit and date in the manuscript are read from git (`run_all.preregistration_commit`):
  the first commit from which the `success_criteria` block equals the current one (479693e, 2026-12-04 15:48;
  the first out-of-sample run logged 15:55 the same day).
* Final reproducibility gate (2026-12-05, commit d938cb5): `results/` moved aside, `run_all.py --phase2` from
  cached raw data (34 min). `results/reproducibility_check.csv`: against the committed results, 56 of 56 result files
  pass at 1e-10 (the two logs are not compared). Against the run before the seasonal-adjustment correction (3bb22d4),
  `criteria.json`, the market and industry index files, panel, rotation, ML, subperiod and robustness files pass; the
  8 that differ are the MD&A-sample (FinBERT) files and their timing rows, one Phase 1 diagnostic month
  (`fs_sa`, 1994-04) and text edited since. `results/phase2_run.log`, a console copy placed by hand, is removed.

## Look-ahead controls

* A filing dated in month t enters the index value for month t, used only for returns from month t+1 onwards.
* Out-of-sample slopes, historical means, standardisation, detrending and timing weights at t use data through t.
* `tests/test_lookahead.py` shocks all filings, returns and predictors dated after T and checks that no index value,
  forecast or portfolio weight dated T or earlier changes.
