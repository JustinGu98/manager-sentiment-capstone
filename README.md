# Manager Sentiment and Stock Returns: replication, long sample, industry panel and language models

Type B capstone, AI for Finance (Prof. Josep Gisbert), Master in Finance, IE Business School.

**Does manager sentiment, measured from the textual tone of corporate filings, predict stock returns out of sample,
at the market level and across the 48 Fama-French industries, over a sample more than twice as long as that of
Jiang, Lee, Martin and Zhou (2019, JFE 132(1)), and do language models measure manager tone better than the
paper's dictionary approach?**

## Plan and status

| Phase | Content | Status |
|---|---|---|
| 0 | Paper design, data feasibility, power, criteria (`docs/phase0_paper_and_data.md`) | Done, approved 2026-12-04 |
| 1 | Faithful replication over 2003-2014: authors' published index first, then our filings-only index; fidelity and deviations tables (`results/tables/`) | Done. Pre-registered fidelity criterion (c) not met. Fidelity fix after review: index variants chosen only by correlation with the authors' index (annex `tables/fidelity_variants.tex`), fidelity test rerun once (post hoc): not met either (`results/criteria.json`); form-type seasonal adjustment fixed before Phase 2. Awaiting review |
| 2 | Long sample (1997-2025), 43-industry panel (financial and utility SICs excluded), ML forecast combinations, FinBERT tone index | Done (`run_all.py --phase2`, about 2 h). Criteria (a) and (b) not met (`results/criteria.json`) |
| 3 | Market timing, industry rotation, subperiods, robustness; post hoc constant-weight diagnostic of the OLS timing gain (requested after review) | Done, approved 2026-12-05 |
| 4 | LaTeX manuscript (`manuscript/main.tex`, `main.pdf`); body word count with `scripts/wordcount.sh` | Draft, awaiting review |

## Data

| Source | Use | In git |
|---|---|---|
| SRAF Loughran-McDonald 10X Summaries 1993-2025 (Notre Dame) | Firm tone of 10-K/10-Q filings | **No** (`data/raw/sraf/`, academic non-commercial terms, 197 MB) |
| Ken French: 48 industries (VW), FF3, FF5, momentum, SIC definitions | Returns and factors | Yes |
| Goyal and Welch predictors (2025 update) | Market return (S&P 500) and 14 predictors | Yes |
| Baker and Wurgler sentiment; Huang, Jiang, Tu and Zhou aligned sentiment | Benchmarks | Yes |
| Authors' manager sentiment index 2003-2017 and update note (Guofu Zhou's site) | Fidelity benchmark | Yes |
| SRAF cleaned 10-X texts (Stage One parse), all ten archives 1993-2025, and the LM Master Dictionary 1993-2025 | Word counts by section; MD&A text of the FinBERT sample (`data/raw/sraf/mdna/`); FinBERT scores (`data/raw/sraf/derived/`) | **No** (`data/raw/sraf/`, academic non-commercial terms, about 55 GB) |

Every file is listed in `data/raw/manifest.json` with URL, download date, size and SHA-256.
A fresh clone downloads the SRAF file again and checks it against the manifest.

## Reproduce

```bash
conda activate storm                  # or: pip install -r requirements.txt
python -m pytest -q tests             # look-ahead and pipeline tests
python scripts/build_text_counts.py   # word counts from the ten SRAF cleaned archives (about 2 h; cached)
python run_all.py --phase2            # Phases 1 to 3: results/ CSVs, tables, figures, numbers.tex (about 1 h with
                                      # cached FinBERT scores; scoring the 10,440 MD&A sections adds about 80 min)
python run_all.py                     # Phase 1 only; rebuilds the tables, figures and macros of Phases 2 and 3
                                      # from the existing result files
cd manuscript && latexmk -pdf main.tex   # bibliography style plainnat-hyphen.bst: plainnat with plain hyphens in pages
sh scripts/wordcount.sh               # body word count on the rendered PDF (needs pypdf)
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
