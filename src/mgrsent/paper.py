"""Numbers reported by Jiang, Lee, Martin and Zhou (2019, JFE 132(1)) and by the authors' 2019 update note.

All transcribed from the published article (JFE pages) and from the authors' update note
(https://guofuzhou.github.io/JLMZ_update.pdf; not in git, not read by the code). Returns in percent.
"""

# Table 2, p. 133: in-sample S_MS, 2003:01-2014:12. h: (alpha, t_alpha, beta, t_beta, R2 %)
TABLE2 = {1: (0.76, 2.39, -1.26, -3.57, 9.75), 3: (2.35, 2.82, -3.85, -4.11, 24.92),
          6: (4.59, 2.67, -6.03, -3.21, 25.80), 9: (6.69, 2.58, -7.73, -2.97, 27.15),
          12: (8.47, 2.40, -8.58, -2.54, 25.39), 24: (15.27, 1.92, -11.64, -2.11, 20.41),
          36: (20.17, 1.56, -12.43, -2.50, 16.18)}

# Table 4 Panel A, p. 134: h = 1, (beta, t, R2 %)
TABLE4A = {"fs": (-1.15, -3.25, 8.10), "fsp": (-0.61, -1.90, 2.28), "fsn": (-0.93, -2.57, 5.42),
           "fsv": (-0.95, -3.13, 5.52), "cc": (-0.81, -2.13, 4.05), "rc": (-1.28, -3.67, 10.3)}

# Table 4 Panel B, p. 134: S_MS in-sample R2 (%) by regime
TABLE4B = {"rec": 20.4, "exp": 0.75, "high": 12.9, "low": 6.93}

# Table 1, p. 131: correlations 2003:01-2014:12
TABLE1 = {("ms", "fs"): 0.79, ("ms", "bw"): 0.53, ("ms", "hjtz"): 0.10, ("fs", "bw"): 0.61, ("fs", "hjtz"): 0.24,
          ("bw", "hjtz"): 0.22}

# Table 6, p. 137: univariate in sample, h = 1 (beta, t, R2 %)
TABLE6 = {"bw": (-0.91, -2.96, 5.11), "hjtz": (-1.17, -2.24, 8.45)}

# Table 9, p. 140: OOS 2007:01-2014:12 (R2_OS %, MSFE-adj, R2_OS rec %, R2_OS exp %)
TABLE9 = {"ms": (8.38, 2.55, 18.8, -1.20), "c": (7.94, 2.07, 12.8, -7.27), "bw": (4.54, 2.56, 5.60, 3.57),
          "hjtz": (3.14, 1.66, 9.38, -1.91)}

# Table 10, p. 142: gamma = 5 (CER gain %, Sharpe) without costs and with 50 bp
TABLE10 = {"ms": (7.92, 0.17, 7.86, 0.17), "c": (8.11, 0.16, 8.06, 0.16), "bw": (9.06, 0.19, 8.97, 0.19),
           "hjtz": (8.79, 0.18, 8.73, 0.17)}
MARKET_SHARPE = -0.02  # p. 141, buy and hold over 2007:01-2014:12

# Update note (Oct 2019), sample 2003:01-2017:12. Table 1: regression-combined index; Table 2: equal-weighted.
UPDATE_RC = {1: (0.71, 2.53, -0.78, -2.90, 4.16), 3: (2.19, 4.19, -2.12, -4.23, 8.48),
             6: (4.14, 5.14, -3.52, -4.46, 9.66), 12: (7.93, 6.97, -4.83, -4.87, 9.19)}
UPDATE_EW = {1: (0.71, 2.51, -0.51, -1.99, 1.73), 3: (2.19, 4.12, -1.54, -3.79, 4.44),
             6: (4.14, 5.05, -2.82, -5.09, 6.17), 12: (7.93, 6.85, -3.77, -4.78, 5.57)}
# Update note Table 5: OOS 2007:01-2017:12 (R2_OS %, MSFE-adj, R2_OS rec %), regression-combined index
UPDATE_OOS = {1: (2.62, 1.76, 10.39), 3: (5.11, 2.54, 14.63), 6: (6.91, 3.46, 11.04), 12: (6.31, 3.69, 11.79)}
