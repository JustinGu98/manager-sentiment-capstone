# Phase 0: Paper and data (checked 2026-12-04)

Paper: Jiang, F., Lee, J., Martin, X. and Zhou, G. (2019), "Manager sentiment and stock returns", *Journal of
Financial Economics* 132(1), 126-149, doi:10.1016/j.jfineco.2018.10.001.

**Source used.** The AEF link (`down.aefweb.net/WorkingPapers/w677.pdf`) serves the **published JFE article**
(23 pages, pp. 126-149), so every item below was checked against the published version. Page numbers are JFE
pages. The NUS link (`rmi.nus.edu.sg/.../6.-Fuwei-Jiang.pdf`) is behind bot protection (Incapsula) and could not
be downloaded. Nothing below rests on a working paper only. A separate source is the authors' **update note**
(`guofuzhou.github.io/JLMZ_update.pdf`, 25 Oct 2019), marked *[update note]*.

---------------------------------------------------------------------------------------------------------------

## 1. The paper's design

### 1.1 Firm-level tone (Section 2.1, pp. 129-130)

| Item | Paper | Ref. |
|---|---|---|
| Dictionary | Loughran and McDonald (2011) positive and negative word lists, bag of words | p. 129 |
| Firm tone | (N positive − N negative) / total word count of the document. No negation adjustment | p. 129 |
| Filings | 10-K and 10-Q from EDGAR, **entire document** (not MD&A: LM 2011 find similar words and MD&A loses observations). Images, tables, exhibits, HTML and other non-text removed, following Li (2008, 2010) | p. 129 |
| Filing sample | 264,335 10-Ks and 10-Qs, 10,414 firms, 2003:01 to 2014:12. Excludes financial and utility firms and firms with missing or negative Compustat total assets. Average length: 10-K about 42,000 words, 10-Q about 15,000 | p. 129 |
| Conference calls | Factiva FD Wire earnings calls. Compustat non-financial, non-utility firms with positive assets, matched to Factiva by name: 6,715 of 11,336 firms matched, giving 113,570 transcripts for 5,859 firms (fiscal 2002Q4 to 2014Q3) | p. 129 |
| Start date | 2003 (Reg FD in 2000; calls public from late 2002; SOX in 2002 may have changed filing content) | p. 129 |

### 1.2 Aggregation into a monthly index (pp. 129-131)

* **S_CC**: simple (equal-weighted) cross-sectional average of call tone in each month, then a **4-month moving
  average weighted by the number of calls** in each month (removes earnings-season seasonality). p. 129.
* **S_FS**: average tone of all 10-Ks and 10-Qs filed in the month, then the same 4-month count-weighted moving
  average. This equals the pooled average tone of all filings in months t-3 to t. p. 129.
* Each component standardised (mean 0, sd 1, following Baker and Wurgler), then
  **S_MS = 0.5 S_CC + 0.5 S_FS** (Eq. 1, p. 129). Equal weights are justified as robust to parameter uncertainty
  (p. 130).
* **No orthogonalisation and no PLS step** in S_MS. (PLS appears only in the benchmark S_HJTZ.)
* Alternatives (pp. 130-131, Table 4): regression-combined **S_RC = 0.37 S_CC + 0.63 S_FS** (Eq. 2, Cochrane and
  Piazzesi weights from a full-sample return regression, so in-sample only); value-weighted S_CCV, S_FSV;
  positive-only and negative-only versions (S_CCP, S_CCN, S_FSP, S_FSN).
* Timing: "filed in each month" (Fig. 1 caption, p. 130). S_MS at month t uses documents dated in month t and
  predicts the return of month t+1.

### 1.3 Data on returns, predictors and benchmarks (Section 2.2, pp. 131-132)

* Market: monthly S&P 500 return including dividends minus the risk-free rate, from Goyal's website.
* 14 Goyal and Welch (2008) predictors: DP, DY, EP, DE, SVAR, BM, NTIS, TBL, LTY, LTR, TMS, DFY, DFR, INFL (INFL
  lagged two months), plus ECON (first principal component). p. 132.
* Five sentiment benchmarks: Baker and Wurgler S_BW; Huang, Jiang, Tu and Zhou (2015) aligned S_HJTZ (PLS); Michigan
  consumer sentiment; Conference Board confidence; FEARS (2004:07 to 2011:12). p. 131.

### 1.4 Prediction regressions and tests

| Element | Paper | Ref. |
|---|---|---|
| In-sample model | R^m_{t→t+h} = α + β S^MS_t + ε, cumulative excess return in %, S standardised | Eq. 3, p. 132 |
| Horizons | 1, 3, 6, 9, 12, 24, 36 months | Table 2, p. 133 |
| Inference | Newey-West t; one-sided H_A: β < 0 (Inoue and Kilian); wild-bootstrap p-values (untabulated) | p. 132 |
| In-sample period | 2003:01 to 2014:12 | Table 2 |
| Subperiod R² | NBER recession and expansion R² (Eq. 4); high and low sentiment (previous month above or below median) | Table 4B, p. 135 |
| Controls | Bivariate with each GW variable and ECON (Table 5); with each sentiment index (Table 6); Granger tests, 5 lags (Table 7); Harvey, Leybourne and Newbold (1998) encompassing tests (Table 8) | pp. 135-139 |
| OOS forecasts | Recursive (expanding) OLS, R̂_{t+1} = α̂_t + β̂_t S_{1:t;t}. The sentiment measure is "recursively estimated", i.e. standardised (and for S_MS combined) with data through t only | Eq. 10, p. 139 |
| OOS split | Initial estimation 2003:01 to 2006:12 (48 months), evaluation **2007:01 to 2014:12** (96 forecasts) | p. 139 |
| Benchmark | Historical average of returns from the start of the sample to t | Eq. 12, p. 140 |
| Statistics | Campbell-Thompson R²_OS (Eq. 11); Clark-West (2007) MSFE-adj, one-sided | p. 140 |
| Combination | S_C: combination forecast from S_CC and S_FS | p. 139 |

### 1.5 Economic tests (Section 4.2, pp. 140-142)

* Mean-variance investor, **γ = 5**, weight w_t = (1/γ) R̂_{t+1} / σ̂²_{t+1} (Eq. 13), σ̂² from a **5-year (60-month)
  rolling window** of past monthly returns, w_t in **[0, 1.5]**. Portfolio R_p = w R^m + R_f (Eq. 14).
* CER = μ̂ − 0.5 γ σ̂² (Eq. 15); CER gain = CER(predictive) − CER(historical mean), × 12. Monthly Sharpe ratio.
* Transaction costs: **50 bp** (application to turnover not specified).

### 1.6 Cross-section (Sections 3.2 and 5.3)

* Firm-level regressions of buy-and-hold returns ([0,3] days, 1 to 12 months) on firm tone with LM controls and
  FF48 industry dummies (Table 3, p. 134). Needs CRSP, Compustat, institutional ownership: not feasible here.
* 15 characteristic-sorted decile portfolios (investment, SA index, payout, leverage, O-score, ROE, SUE, B/M,
  price, turnover, idiosyncratic volatility, beta, sentiment beta, age, size), regressed on lagged S_MS (Fig. 2,
  Table 13, pp. 145-147). Needs CRSP and Compustat. **The paper has no industry-level analysis**; our 48-industry
  panel is therefore an extension, not a replication.
* Channels (Tables 11 and 12): aggregate SUE and ROA, aggregate investment growth (Compustat). Not replicated.

### 1.7 Main reported numbers (targets for the fidelity table)

| Statistic | Value | Ref. |
|---|---|---|
| S_MS in sample, h=1: α, β (t), R² | 0.76%, −1.26 (−3.57), 9.75% | Table 2, p. 133 |
| S_MS h=3/6/12/24/36: β (t), R² | −3.85 (−4.11) 24.92%; −6.03 (−3.21) 25.80%; −8.58 (−2.54) 25.39%; −11.64 (−2.11) 20.41%; −12.43 (−2.50) 16.18% | Table 2 |
| **S_FS alone, h=1: β (t), R²** (our closest analogue) | **−1.15 (−3.25), 8.10%** | Table 4A, p. 134 |
| S_FSV (value-weighted), S_FSP, S_FSN | −0.95 (−3.13) 5.52%; −0.61 (−1.90) 2.28%; −0.93 (−2.57) 5.42% | Table 4A |
| S_CC alone; S_RC | −0.81 (−2.13) 4.05%; −1.28 (−3.67) 10.3% | Table 4A |
| R² recession / expansion; high / low sentiment | 20.4% / 0.75%; 12.9% / 6.93% | Table 4B, p. 134 |
| Correlations: S_MS with S_FS, S_CC, S_BW, S_HJTZ; S_CC with S_FS | 0.79, 0.78, 0.53, 0.10; 0.21 | Table 1, p. 131 |
| S_BW, S_HJTZ in sample R² | 5.11%, 8.45% | Table 6, p. 137 |
| **S_MS OOS R²_OS, MSFE-adj** | **8.38%, 2.55** (rec 18.8%, exp −1.20%) | Table 9, p. 140 |
| S_C; S_BW; S_HJTZ OOS | 7.94% (2.07); 4.54% (2.56); 3.14% (1.66) | Table 9 |
| **S_MS CER gain, Sharpe (monthly)**, 0 / 50 bp | **7.92%, 0.17 / 7.86%, 0.17**; market Sharpe −0.02 | Table 10, p. 142 |
| S_BW; S_HJTZ CER gain, Sharpe | 9.06%, 0.19; 8.79%, 0.18 | Table 10 |

### 1.8 What the authors' update note shows *[update note]*

With data extended to 2017:12 (same filings, more conference calls), the **equal-weighted S_MS** gives β = −0.51
(t −1.99), **R² = 1.73%** at h=1 (Table 2 of the note), against 9.75% in the JFE paper. The authors switch to a
regression-based combination (Lin, Wu and Zhou 2018): β −0.78 (t −2.90), R² 4.16%, OOS R²_OS 2.62% (MSFE-adj
1.76) for 2007:01 to 2017:12. In the joint regression, **S_FS carries the predictability and S_CC is
insignificant** (β_CC 0.08, t 0.20). Two implications: the headline result weakens sharply with three more years,
which is exactly what a long-sample test should probe; and the filing-only index is the component that matters, so
dropping calls costs less than it seems.

### 1.9 Ambiguities to resolve by assumption (all documented as deviations)

1. Moving average: trailing or centred is not stated. We use **trailing** (t-3 to t), the only real-time choice.
2. In-sample standardisation uses the full sample; OOS is "recursive". We standardise with data through t only.
3. Historical-mean benchmark starts at the first sample month (Eq. 12); we follow this (2003:01).
4. Denominator "total word count": SRAF's N_Words counts tokens in the LM Master Dictionary.
5. Whether 10-KSB/10-QSB and amendments are included is not stated (see 2a).
6. How the 50 bp cost applies is not stated; we charge it per unit of change in the equity weight.
7. Typos noted: p. 136 says "Panel B of Table 4" for Table 5; Eq. 15 writes μ̂_n for μ̂_p. No effect.

---------------------------------------------------------------------------------------------------------------

## 2. Data feasibility

| # | Source | URL | Coverage | Freq. | Terms | Status |
|---|---|---|---|---|---|---|
| a | **SRAF Loughran-McDonald 10X Summaries** | https://sraf.nd.edu/sec-edgar-data/lm_10x_summaries/ (file on Google Drive) | 1,249,506 filings, filing dates **1993-08-13 to 2025-12-31**; all 10-X variants | Filing | "Free for academic researchers ... non-commercial purposes", "as is" (SRAF home page, updated 3/2026) | **Downloaded** (197 MB) to `data/raw/sraf/`, **not in git**, SHA-256 in manifest |
| b | Ken French: 48 industries (VW, monthly), FF3, FF5, momentum, Siccodes48 | `mba.tuck.dartmouth.edu/.../ftp/` | **1926-07 to 2026-09** (CRSP 202609 build) | Monthly | Free, cite the library | Downloaded, in git |
| c1 | Goyal and Welch predictors (2025 update) | sites.google.com/view/agoyal145 → Drive file `1qwpl2R...` | **1871 to 2025-12**; all 14 predictors and CRSP_SPvw (S&P 500 incl. dividends), Rfree | Monthly | Public academic data, cite | Downloaded, in git. Since 2022 lty from FRED, ltr/corpr from Bloomberg indices |
| c2 | Baker and Wurgler SENT, SENT_ORTH | https://pages.stern.nyu.edu/~jwurgler/data/SENTIMENT.xlsx | to **2025-12** (updated March 2026); includes NBER recession dummy | Monthly | Public, cite | Downloaded, in git |
| c3 | Huang, Jiang, Tu and Zhou aligned (PLS) sentiment | https://guofuzhou.github.io/PLS_Sentiment_indices.xlsx | **1965-07 to 2023-12** | Monthly | Public, cite | Downloaded, in git |
| c4 | **Authors' manager sentiment index** | https://guofuzhou.github.io/JLMZ_MS_Index2017.xlsx | **2003-01 to 2017-12**, one column, standardised | Monthly | Public, cite | Downloaded, in git. **This is the updated 2017 index (more calls), probably the regression-combined version, not the JFE index** |
| d | SEC EDGAR full text | https://www.sec.gov/Archives/edgar/data/ | 1993 onwards | Filing | Content "free to access and reuse" (SEC Webmaster FAQ) | Feasible; needs a declared User-Agent with contact email (see 2d) |
| e | FactSet transcripts | IE access | n/a | Call | Academic licence, no redistribution | Not tested (you will check) |

### 2a. SRAF 10X Summaries

* **Fields** (verified in the file header): CIK, FILING_DATE (YYYYMMDD), ACC_NUM, CPR (period of report), FORM_TYPE,
  CoName, SIC (header SIC; −99 if missing, 1.1% of rows), **FFInd** (FF48 from SIC; missing SIC → 48 Other),
  N_Words, N_Unique_Words, **N_Negative, N_Positive**, N_Uncertainty, N_Litigious, N_StrongModal, N_WeakModal,
  N_Constraining, N_Complexity, N_Negation, GrossFileSize, NetFileSize, NonTextDocTypeChars, HTMLChars, XBRLChars,
  XMLChars, N_Exhibits. No total assets and no market value.
* Counts come from SRAF's Stage One parse of the **whole filing** (HTML, ASCII-encoded objects, XBRL removed), as in
  the paper, but with the **current** LM lists (Master Dictionary 1993-2025, updated March 2026), not the 2011 lists.
* Form types use SRAF spellings: `10-K`, `10-K405`, `10-KT`, `10KT405`, `10-Q`, `10-QT`, `10KSB`, `10KSB40`, `10QSB`,
  amendments end in `-A`. 33,260 rows are duplicate accession numbers (co-registrants filing one document): keep one.
* Coverage (original filings, all variants, per year): 1995: 18.8k, 1996: 39.0k, **1997: 48.9k**, 2003: 44.1k,
  2008: 41.8k, 2014: 31.0k, 2025: 24.0k. EDGAR phase-in ends in May 1996; **1997 is the first full year**.
* **SB forms**: 10-KSB/10-QSB (small business) run to 2008 and vanish in 2009, when those firms switch to 10-K/10-Q
  (10-Q count jumps from 20.1k in 2007 to 27.0k in 2008). Excluding SB forms creates a composition break in
  2008 exactly at the crisis; including them keeps a stable universe.
* Paper-window check (2003 to 2014, ex financial and utility FF48 industries 31, 44-47, originals only):
  without SB forms **271,217** filings (20,375 CIKs); with SB forms 328,726 (21,829 CIKs). Paper: 264,335 (10,414
  firms; fewer firms because of the Compustat match).
* **FFInd vs Ken French**: I rebuilt the FF48 map from `Siccodes48.txt` (598 SIC ranges, unmatched → 48) and applied
  it to SRAF's SIC: **0 mismatches in 1,249,506 filings**. The definitions match. Remaining difference: SRAF uses the
  EDGAR header SIC at the filing date; Ken French assigns firms with CRSP/Compustat SIC each June. Firm-level
  classifications can therefore differ; this is a documented deviation.
* **Industry depth** (1997-2025, 4-month windows, all forms): with a minimum of 10 filings per industry-window,
  267 of 16,704 industry-months (1.6%) are missing, in 7 industries (Smoke 127, Soda 73, Txtls 39, Coal 21, ...).
  With a minimum of 5, only 1 is missing.
* **Fidelity pre-check (no returns used).** A draft filing-only index (equal-weighted tone, 4-month pooled,
  ex financials and utilities) correlates with the authors' published index over 2003-2014 at **0.52 with SB forms**
  and 0.46 without; with Baker-Wurgler at 0.30 (authors' index vs BW: 0.50). Moderate, as expected: their index
  includes calls and a different weighting. The index is very persistent (AR(1) 0.97).
* **Non-stationarity (important).** Annual mean filing tone falls from −0.77% (1994) to −1.27% (2003), is flat at
  about −1.10% from 2005 to 2019, and drops to about −1.22% from 2020 onwards. Likely causes: more risk-factor
  language, SOX, the 2005 Item 1A mandate, dictionary vintage, COVID disclosures. A raw level index over 1997-2025
  has trends and level shifts, so the long-sample predictor needs explicit treatment (Section 4).

### 2b. Ken French

Market excess return (Mkt-RF) and RF from FF3; 48 VW industries; FF5 and UMD for alphas. Ends 2026-09. Since SRAF
ends 2025-12, the last forecast target is **2026-01**. Checked: the VW monthly industry returns have no missing values (−99.99) after 1969-06, so none in our sample.

### 2c. Benchmarks

* GW predictors to 2025-12: all 14 variables available. Market return for **fidelity**: CRSP_SPvw − Rfree (paper's
  definition). For the **long sample**: Ken French Mkt-RF (needed for 2026-01, and consistent with the industries).
* Caveat: BW and HJTZ are estimated on their full samples (PCA and PLS), so they carry look-ahead. They are
  benchmarks only and never enter the ML feature set.
* **Authors' index**: published, 2003-01 to 2017-12. Use: (i) correlation with our filing index; (ii) **code check**:
  running our regression code on their index over 2003:01-2017:12 should reproduce the update note's numbers
  (β −0.78, t −2.90, R² 4.16%; or the equal-weighted ones if the file is that version), which separates code
  errors from data deviations.
* Michigan, Conference Board and FEARS are not needed for the main question and are left out (FEARS ends 2011;
  Conference Board is licensed). This is a documented scope cut.

### 2d. SEC EDGAR for the language-model extension

* Fair access (sec.gov "Accessing EDGAR Data" and Webmaster FAQ, read 2026-12-04): "Current max request rate: 10
  requests/second"; declare a User-Agent like "Sample Company Name AdminContact@<sample company domain>.com"; "Download
  only what you need". Undeclared clients get 403 (confirmed: my test request without contact was refused).
  EDGAR content is "free to access and reuse".
* Plan: 5 requests per second (half the limit), declared User-Agent, local cache, resume on failure. Per filing:
  1 request for the filing index, 1 for the primary document (not the full submission .txt, which can be tens of
  MB in the XBRL era).
* **I need your approval of the User-Agent contact.** SEC wants a reachable email; the GitHub noreply address is not
  one. Proposed: `"Justin Guenther IE-MiF-capstone <your email>"`. I will not send any email address to SEC until
  you confirm which one.
* Sample size: see Section 5 (about 10,400 filings, about 21,000 requests, about 1.2 hours at 5/s, 10 to 15 GB
  transient, about 1 GB of extracted MD&A text kept, out of git).

### 2e. FactSet (what the call component would need; main results do not depend on it)

1. Earnings-call transcripts (FactSet CallStreet / Events & Transcripts) **2002-10 to 2025-12**, full text, with
   the event date (call month decides the index month).
2. Identifiers mappable to SEC CIK or SIC (ticker, CUSIP or FactSet entity with SIC) to drop financials and
   utilities and assign FF48 industries.
3. Coverage counts per year, to compare with the paper's 113,570 calls for 5,859 firms in 2003-2014.
4. Optional: section split (management presentation vs Q&A) and speaker roles, for a management-only tone.
5. Licence check: local text processing allowed, only monthly aggregates stored in the repo, no transcript text.
Then S_CC = monthly equal-weighted mean of (pos − neg)/words per call, 4-month count-weighted average,
standardised recursively, and S_MS = 0.5 S_CC + 0.5 S_FS, as a fidelity layer only.

---------------------------------------------------------------------------------------------------------------

## 3. Statistical power design and expected observations

Timing rule (all designs): a filing dated in month t enters the index value S_t, which is known at the end of t
and used to forecast the return of month t+1. Equivalently, a filing affects forecasts only from the month after
its filing date. Every estimate (standardisation, detrending, slopes, hyperparameters, weights) used at the end
of month t uses data through t only.

| Design | Index months | Return months | In-sample obs | OOS forecasts |
|---|---|---|---|---|
| Fidelity (paper window) | 2003:01-2014:12 | 2003:02-2015:01 | 144 (h=1) | 96 (2007:01-2014:12) |
| Authors' index code check | 2003:01-2017:12 | to 2018:01 | 180 | 132 (2007:01-2017:12) |
| Long sample, market | 1997:01-2025:12 | 1997:02-2026:01 | 348 | **253 (2005:01-2026:01)** |
| Industry panel | 48 × 348 | | 16,704 (about 16,440 after the 10-filing minimum) | **48 × 253 = 12,144 (about 11,950)** |
| Industry rotation | | | | 253 monthly portfolio returns |
| LM index (MD&A sample) | 1997:01-2025:12 | | 348 | 253 |

Power (rough). For one monthly series with T = 253, a one-sided 5% test of the slope has 50% power at R² ≈
1.645²/253 ≈ 1.1% and 80% power at R² ≈ 2.5%. The paper's 9.75% would be easy to detect; the update note's 1.73%
would be borderline. The panel adds power only through the industry-specific part of sentiment and returns:
industry returns share a large market component, so the 12,144 observations are far from independent. That is
why inference clusters by month (panel Clark-West on monthly cross-sectional averages, Newey-West across months).

---------------------------------------------------------------------------------------------------------------

## 4. Proposed pre-registered success criteria (for your approval)

**Predictor for the long sample and the panel (non-stationarity).** Because of the trends and level shifts above,
the long-sample predictor is the **deviation of the tone index from its own trailing 36-month mean**, divided by
the expanding standard deviation of that deviation (both through t only): "sentiment relative to its recent
norm". The paper's level index, standardised recursively, is the robustness variant (and the fidelity predictor).
This needs 36 months of history, which is why the OOS period starts in 2005:01 (training 1999:12-2004:12 for the
detrended predictor).

**(a) Primary, statistical (industry panel).** OOS 2005:01-2026:01, 48 FF industries, each industry's sentiment
predicting its own next-month VW excess return. Forecast for industry i: its expanding historical mean plus
b̂_t × z_{i,t}, where b̂_t is the pooled within-industry OLS slope estimated on data through t (common slope,
industry intercepts). Benchmark: industry expanding historical mean. Met only if **all three** hold:
1. pooled R²_OS > 0;
2. panel Clark-West: monthly cross-sectional mean of f_{i,t+1} = e²_bench − e²_model + (f̂_bench − f̂_model)²,
   Newey-West t with 6 lags, **one-sided p < 0.05**;
3. the pooled full-sample predictive slope is **negative** (month-clustered t reported).

**(b) Economic (industry rotation).** Each month, rank industries on z_{i,t}; **long the bottom quintile, short the
top quintile** (equal weights within legs, about 10 industries each), held for month t+1, OOS 2005:01-2026:01.
Turnover = Σ|w_t − w_{t-1}^drifted|; costs **10 bp per unit of turnover** (0 and 25 bp as robustness). Met if
**net Sharpe > 0 and net alpha > 0** against **FF5 + momentum** (Newey-West 6 lags), with a **one-sided
stationary-bootstrap p-value ≤ 0.05 for the net alpha** (mean block 6, 10,000 replications). FF3 + momentum alpha
and Sharpe bootstrap intervals reported alongside.

**(c) Fidelity (secondary).** Over 2007:01-2014:12, our market-level filing index (S_FS, level, recursively
standardised, as in the paper) has **R²_OS > 0 and Clark-West one-sided p < 0.10**.

Everything else (market-level long sample, ML combinations, LM index, market timing, subperiods, weighting,
10-K only) is secondary or robustness. Market timing settings: **γ = 5**, w in [0, 1.5], 60-month rolling
variance, as in the paper; costs 10 bp main, 0, 25 and the paper's 50 bp reported.

---------------------------------------------------------------------------------------------------------------

## 5. Proposed language-model extension (runs after the main analysis, never on its critical path)

* **Model**: `yiyanghkust/finbert-tone` (Huang, Wang and Yang, *Contemporary Accounting Research* 2022, to be
  verified in Phase 4): BERT pre-trained on 10-K/10-Q (2.5B tokens), earnings calls (1.3B) and analyst reports
  (1.1B), fine-tuned on 10,000 labelled analyst-report sentences. Runs locally (Apple M5, MPS available,
  `transformers` and `torch` already in the `storm` env). Its model card states no licence; we only run it
  locally and redistribute nothing. Alternative: `ProsusAI/finbert` (CC BY-NC-SA 4.0, trained on news).
* **Text**: MD&A (10-K Item 7; 10-Q Part I Item 2) from EDGAR. **Sample**: stratified random sample of **30
  filings per month**, 1997:01-2025:12, ex financials and utilities, 10-K and 10-Q in proportion to that month's
  filings, fixed seed; if MD&A extraction fails, take the next filing in the pre-drawn random order. About 10,440
  filings; extraction success rate reported.
* **Tone**: sentence-level FinBERT labels; document tone = (positive − negative sentences) / sentences, mirroring
  the dictionary formula. About 3 million sentences, roughly 1 to 2 hours on MPS.
* **Validation**: (i) document-level correlation with LM dictionary tone **on the same MD&A text**; (ii) with SRAF
  full-document tone of the same filing; (iii) monthly index correlations; (iv) optional: you label 200 random
  sentences and we report each method's accuracy.
* **Use**: three market-level indices on the same sample (MD&A-dictionary, MD&A-FinBERT, full-SRAF) in the same
  OOS design; the FinBERT-vs-dictionary comparison on identical documents isolates the measurement question. MSFE
  difference tested with Diebold-Mariano (non-nested). The sample is too thin per industry, so the LM index is
  market-level only. If you confirm FactSet, transcripts could replace or add to MD&A.

---------------------------------------------------------------------------------------------------------------

## 6. Proposed sample split, refits, models and grids

* **Windows**: expanding. Market and panel: training from 1997:02 (detrended predictor from 1999:12), OOS
  2005:01-2026:01. Fidelity: as the paper (2003:01-2006:12 initial, 2007:01-2014:12 OOS).
* **Refit**: linear coefficients and standardisation every month; ML hyperparameters re-tuned **every 12 months
  (each January)** by **forward-chaining CV inside the training window** (5 folds, validation block = max(12,
  10% of the training months), each block predicted by a model fitted on all earlier months, loss = MSE); tree
  models refit monthly with the current hyperparameters.
* **Features (market-level ML)**: filing sentiment (detrended and level) + the 14 GW predictors (GW lags, INFL lagged
  an extra month), standardised inside the training window. BW and HJTZ excluded (full-sample look-ahead).
* **Models and grids** (inputs standardised):

| Model | Grid |
|---|---|
| OLS | univariate sentiment; kitchen sink (no tuning) |
| Ridge | α ∈ logspace(−4, 6, 41) |
| Elastic net | α ∈ logspace(−6, 2, 33); l1_ratio ∈ {0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99} |
| Random forest | 500 trees; max_depth ∈ {1, 2, 3, 4, 6, 8, None}; min_samples_leaf ∈ {5, 10, 20, 40, 80}; max_features ∈ {0.2, 0.33, 0.5, 0.75, 1.0} |
| Gradient boosting (sklearn) | learning_rate ∈ {0.003, 0.01, 0.03, 0.1, 0.3}; n_estimators ∈ {25, 50, 100, 200, 400, 800}; max_depth ∈ {1, 2, 3, 4}; subsample 0.7; min_samples_leaf ∈ {5, 10, 20, 40} |

  Boundary selections (any hyperparameter at the edge of its grid) are logged per refit and reported. SHAP
  (TreeExplainer) for RF and GB on each refit, averaged over the OOS period. Bonferroni across the 5 ML models
  (α = 0.05/5 for one-sided Clark-West).
* **Bootstrap**: stationary bootstrap (Politis and Romano), mean block 6 months, 10,000 replications, seed 42.

---------------------------------------------------------------------------------------------------------------

## 7. Decisions (all approved by Justin on 2026-12-04)

Approved as proposed, with these specifications: (2) the 36-month detrending is applied within each industry for the panel;
(7) the SEC User-Agent contact is Justin's IE student email, kept only in the gitignored `.env`; (8) no FactSet and no
conference-call component; the authors' published index is the exact fidelity benchmark (run the paper's market-level
tests with their index first, then our filings-only index over the same window).


1. **Criteria (a)-(c)** as written in Section 4, including the "all three" rule in (a) and the alpha-bootstrap rule in (b).
2. **Long-sample predictor**: trailing 36-month detrended sentiment (recommended) vs the paper's level.
3. **OOS start 2005:01** for long sample and panel (needed by the 36-month detrending; gives 36 pre-2008 months).
4. **Form types**: include 10-KSB/10-QSB with 10-K/10-Q, originals only, no amendments (recommended: stable universe,
   closer to the authors' index) vs 10-K/10-Q only.
5. **Industry panel**: all 48 industries including financials and utilities (each predicts its own return);
   minimum 10 filings per industry-window, else missing.
6. **Rotation**: quintile long-short, equal weights within legs; FF5 + UMD alpha.
7. **LM extension**: FinBERT-tone on a 30-per-month MD&A sample; **the email to declare in the SEC User-Agent**.
8. **FactSet**: whether IE gives transcript access with the items in 2e.
9. Scope cuts: no firm-level (Table 3) or characteristic-portfolio (Table 13) replication, no Michigan,
   Conference Board or FEARS benchmarks, no earnings or investment channels (all need CRSP/Compustat or licences).
