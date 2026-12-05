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
| 3 | Market timing, industry rotation, subperiods, robustness | Done (`results/phase3_*.csv`), awaiting review |
| 4 | Manuscript | Not started |

## Data

| Source | Use | In git |
|---|---|---|
| SRAF Loughran-McDonald 10X Summaries 1993-2025 (Notre Dame) | Firm tone of 10-K/10-Q filings | **No** (`data/raw/sraf/`, academic non-commercial terms, 197 MB) |
| Ken French: 48 industries (VW), FF3, FF5, momentum, SIC definitions | Returns and factors | Yes |
| Goyal and Welch predictors (2025 update) | Market return (S&P 500) and 14 predictors | Yes |
| Baker and Wurgler sentiment; Huang, Jiang, Tu and Zhou aligned sentiment | Benchmarks | Yes |
| Authors' manager sentiment index 2003-2017 and update note (Guofu Zhou's site) | Fidelity benchmark | Yes |
| SRAF cleaned 10-X texts (Stage One parse), 2001-2020 archives, and the LM Master Dictionary 1993-2025 | Word counts by section (whole filing, main document, MD&A) and dictionary vintage for the fidelity variants | **No** (`data/raw/sraf/cleaned/`, about 38 GB; derived counts in `data/raw/sraf/derived/`) |
| SEC EDGAR MD&A sample (planned) | Language-model tone | **No** (`data/raw/edgar/`) |

Every file is listed in `data/raw/manifest.json` with URL, download date, size and SHA-256.
A fresh clone downloads the SRAF file again and checks it against the manifest.

## Reproduce

```bash
conda activate storm               # or: pip install -r requirements.txt
python -m pytest -q tests          # look-ahead tests
python scripts/build_text_counts.py   # optional: word counts from the SRAF cleaned archives (about 30 min);
                                   # run_all.py also builds them on demand, and skips the text variants without them
python run_all.py                  # writes results/ (CSVs, tables/*.tex, figures/*.pdf, numbers.tex); ~10 s after the counts exist
cd manuscript && latexmk -pdf main.tex
```

The EDGAR step of the language-model extension (Phase 2) reads the SEC User-Agent from a gitignored `.env` file
(`SEC_USER_AGENT="Name contact-email"`); no other step needs it.

## Look-ahead controls

* A filing dated in month t enters the index value for month t, used only for returns from month t+1 onwards.
* Out-of-sample slopes, historical means, standardisation, detrending and timing weights at t use data through t.
* `tests/test_lookahead.py` shocks all filings, returns and predictors dated after T and checks that no index value,
  forecast or portfolio weight dated T or earlier changes.
