# Instructions for Claude Code

Project: "Manager Sentiment and Stock Returns", Type B capstone (replication plus extension), AI for Finance
(IE MiF, Prof. Josep Gisbert). Paper replicated: Jiang, Lee, Martin and Zhou (2019), "Manager sentiment and stock
returns", Journal of Financial Economics 132(1), 126-149 (approved list #40).
Read README.md and docs/phase0_paper_and_data.md first.

Conventions follow ~/Desktop/storm-capstone and ~/Desktop/climate-hedge-capstone (config.yaml, src/ package,
run_all.py, tests/, numbers.tex with letters-only macro names, LaTeX manuscript with helvet, navy colours, natbib).
Never modify those repos. Environment: the existing conda env `storm`; add new packages to requirements.txt.

## Approved Phase 0 decisions (2026-12-04)
* Criteria (a) industry panel, (b) industry rotation vs FF5 + momentum, (c) fidelity 2007-2014, as in config.yaml.
* Long-sample predictor: tone minus its trailing 36-month mean (within industry), / expanding sd; level = robustness.
* OOS start 2005:01. Forms: 10-K/10-Q incl. 10-KSB/10-QSB, originals only. Panel: all 48 industries, >= 10 filings
  per 4-month window. Rotation: long bottom quintile, short top quintile, equal weights.
* FinBERT-tone on 30 MD&A per month; SEC User-Agent from `.env` (SEC_USER_AGENT) only.
* No FactSet, no calls component. The authors' published index (2003-2017) is the exact fidelity benchmark.
* Scope cuts: no firm-level or characteristic-portfolio tests, no earnings/investment channels, no MCS/CBC/FEARS.

## Decisions after the Phase 1 review (2026-12-04)
* Fidelity fix: filings-index variants (config `fidelity_variants`, committed before computing anything) are chosen
  ONLY by correlation with the authors' index over 2003-2014; return predictability is never computed for a
  candidate. Every variant and its correlation goes in an annex table. The chosen variant's fidelity test runs once
  and is reported whatever the result (post hoc); the pre-registered index and its result stay in the tables.
* Form-type seasonal adjustment (config `index.seasonal_*`) for every Phase 2 and 3 index: annual-form tone minus
  the trailing 36-month annual-minus-quarterly gap of its aggregation unit (filings before the month only).
* Detrending: trailing 36-month mean needs at least 24 of 36 months.
* The paper's market Sharpe of -0.02 "appears to be mislabelled" (it matches the historical-mean strategy).

## Decisions after the fidelity fix (2026-12-04, before any Phase 2 out-of-sample run)
* Fidelity result approved as it stands: criterion (c) not met (pre-registered p 0.235; post hoc rerun p 0.110).
  Report both, and that the authors' own index reproduces the paper's OOS result with our method. No more index tuning.
* Phase 2/3 text base: chosen main-document variant (config `phase2.text_base`); SRAF summary counts = robustness.
* Phase 2/3 indices exclude SIC 4900-4999 and 6000-6999 (paper p. 129); industries left without an index drop out.
* FinBERT MD&A from the local SRAF cleaned archives 1993-2025; no SEC requests.
* ML sentiment feature: detrended index only; level = robustness run.
* After verification and rebuild: run Phases 2 and 3, then stop with a summary against every pre-registered criterion.

## Decisions after the Phase 3 review (2026-12-05)
* Phases 2 and 3 approved as they stand: criteria (a), (b) and (c) not met.
* Elastic net is not rerun with other settings; its non-convergence is reported as a limitation.
* Post hoc (labelled): the OLS timing strategy against a constant weight equal to its average equity weight,
  same window and costs, CER difference with a bootstrap interval; annex table plus one sentence in the results.
* Manuscript: lead with the replication result (authors' index) and the post-publication and after-cost failure;
  the fidelity gap and its likely cause go in the abstract.

## Decisions after the Phase 4 draft (2026-12-05)
* Seasonal-adjustment correction approved; listed in the deviations table with before/after values
  (`results/phase2_lm_correction.csv`, computed from the saved document scores with the pre-fix formula).
* Financial/utility sensitivity kept, labelled post hoc. The paper excludes these firms (JFE p. 129: "We exclude
  firms in the financial and utility sectors and firms with missing or negative total assets."), so our exclusion
  is not a deviation and the wording stays.

## Manuscript review (2026-12-05)
* Post hoc test of the authors' index over 2015:01-2017:12 (annex Table A5 panel C, one sentence in 3.5).
* No post-publication-decay claims: the design cannot separate decay from measurement (filings index fails in
  2008-2014); the post hoc test is the only direct evidence.
* AI Act wording quotes Annex III point 5(b) and 5(c) from the Official Journal text (OJ L, 12.7.2024, p. 127).
* Final gate: from-scratch rerun, `results/reproducibility_check.csv` (scripts/reproducibility_check.py).

## Data setup (2026-12-05)
* A missing or checksum-mismatched raw file is a hard error (`data.DataError`, names file, folder and source);
  derived word counts are rebuilt when missing and must match the manifest when present. README "Data setup".
* Pre-push decisions (2026-12-05): no history rewrite (old run.log versions with a local path stay); public data
  files stay tracked; the authors' update note (JLMZ_update.pdf) is untracked, gitignored, marked
  "required": false in the manifest and not downloaded (the code never reads it). README "Data sources and terms".

## Workflow and approvals
* Phases: 0 paper and data, 1 faithful replication, 2 extensions, 3 economic value and robustness, 4 manuscript.
  Stop after Phases 0, 1 and 3 and report to Justin before going on.
* Ask Justin before changing the research design, the success criteria or config.yaml.
* The pre-registered success criteria in config.yaml are committed to git before any out-of-sample run and are
  never changed after seeing results. Anything not pre-registered is labelled post hoc or exploratory.
* Do not push to GitHub until Justin says so. Git email is the GitHub noreply address (repo-local config).
* Never send Justin's email or other personal details to an external service (including the SEC User-Agent)
  without his explicit approval. Secrets live only in a gitignored `.env`.

## No look-ahead
* A filing dated in month t enters the index value S_t, used only to forecast returns of month t+1 onwards.
* Every estimate used at month t (standardisation, detrending, slopes, hyperparameters, CV, weights, variance
  forecasts) uses data through t only. Tuning: forward-chaining CV inside the training window only.
* BW and HJTZ indices use full-sample estimation: benchmarks only, never ML features.
* Unit tests shock all data after a date T and check that nothing dated T or earlier changes.

## Data and reproducibility
* `run_all.py` reproduces every table, figure and `results/numbers.tex` from cached raw data in `data/raw/`.
* Every raw file is in `data/raw/manifest.json` (URL, date, bytes, SHA-256). SRAF summaries, EDGAR text, LM
  dictionary and any FactSet data stay out of git (`data/raw/sraf/`, `data/raw/edgar/`, `data/raw/factset/`).
* Main results must not depend on FactSet. EDGAR access: declared User-Agent, at most 5 requests per second.

## Writing rules for the manuscript
* 2,000 to 3,000 words in the body (target 2,800, counted on the rendered PDF), abstract under 250 words.
  Sections: Abstract, Introduction and Business Problem, Data and Methodology, Empirical Results, Conclusion and
  Implementation Risks, Use of Generative AI (Justin's exact wording). Fidelity and deviations tables in the main
  text; annex at most 6 tables, all cited; 4 to 5 figures.
* Every number comes from `results/numbers.tex` or a generated table; never typed by hand.
* Interpretation only from result files. Report weak or negative results plainly.
* Cite only verified references. No em dashes or en dashes in the prose.
