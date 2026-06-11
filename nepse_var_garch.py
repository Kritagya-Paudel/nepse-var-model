"""
NEPSE Portfolio GARCH(1,1)-t VaR Model
Estimates 21-day 99% VaR using GARCH(1,1) with Student-t errors.
Completely self-contained — does not import nepse_var_model.py.
"""

import sys
import subprocess
import warnings
warnings.filterwarnings("ignore")

try:
    import arch  # noqa: F401
except ImportError:
    print("Installing arch library …")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "arch", "--break-system-packages"],
        check=True,
    )

from datetime import date
from math import log, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter
from scipy import stats
from arch import arch_model
from sklearn.covariance import LedoitWolf
import seaborn as sns

# ── Config ────────────────────────────────────────────────────────────────────
CONFIDENCE        = 0.99
LOOKBACK_DAYS     = 280
N_SIMS            = 100_000
HORIZON           = 21
TRADING_DAYS_YEAR = 240
np.random.seed(42)

_CEMF_FALLBACK = {"KEF", "C30MF", "MNMF1", "NICGF2", "CSY", "NICFC", "NIBLGF", "NIBSF2"}

_SCRIPT_DIR   = Path(__file__).resolve().parent
DATA_DIR      = _SCRIPT_DIR / "nepse_data"
MF_INDEX_FILE = DATA_DIR / "NEPSE_MF_INDEX.csv"

# ── NPR formatters ────────────────────────────────────────────────────────────
def _npr(v: float) -> str:
    a = abs(v)
    if a >= 1e7:
        return f"NPR {v/1e7:.2f} Cr"
    if a >= 1e5:
        return f"NPR {v/1e5:.1f} L"
    return f"NPR {v:,.0f}"

def _npr_ax(v: float, _=None) -> str:
    a = abs(v)
    if a >= 1e7:
        return f"{v/1e7:.1f}Cr"
    if a >= 1e5:
        return f"{v/1e5:.0f}L"
    return f"{v:,.0f}"

# ── 1. Portfolio CSV discovery ────────────────────────────────────────────────
def find_portfolio_csv() -> Path:
    candidates = sorted(
        f for f in _SCRIPT_DIR.glob("*.csv")
        if f.name.upper() != "NEPSE_MF_INDEX.CSV"
    )
    if not candidates:
        raise FileNotFoundError(
            f"No portfolio CSV found in {_SCRIPT_DIR}.\n"
            "Place your holdings CSV in the same folder as this script."
        )
    if len(candidates) == 1:
        print(f"Portfolio file detected: {candidates[0].name}\n")
        return candidates[0]
    print("Multiple CSV files found:")
    for i, f in enumerate(candidates, 1):
        print(f"  [{i}] {f.name}")
    while True:
        raw = input("Enter the number of the file to use: ").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(candidates):
            chosen = candidates[int(raw) - 1]
            print(f"Using: {chosen.name}\n")
            return chosen
        print("  Invalid choice — try again.")

# ── 1b. Detect CEMF tickers ───────────────────────────────────────────────────
def detect_cemf_tickers(portfolio_df: pd.DataFrame) -> set:
    """Detect closed-end mutual fund tickers via sector/subsector columns.
    Searches ALL sector-like columns. Falls back to hardcoded set when no
    sector column is present or detection yields no results."""
    sector_cols = [c for c in portfolio_df.columns if "sector" in c.lower()]

    if not sector_cols:
        print(f"  No sector/subsector column — using fallback CEMF list: {sorted(_CEMF_FALLBACK)}")
        return set(_CEMF_FALLBACK)

    def _is_cemf(val: str) -> bool:
        v = str(val).strip().lower()
        if not v or v in ("nan", "none"):
            return False
        tokens = v.split()
        if tokens and tokens[0] == "12":   # NEPSE sector code 12 = mutual funds
            return True
        return "mutual" in v or "close" in v or "fund scheme" in v

    detected = set()
    for col in sector_cols:
        for _, row in portfolio_df.iterrows():
            if _is_cemf(str(row[col])):
                detected.add(row["ticker"])

    if detected:
        print(f"  CEMF tickers detected via {sector_cols}: {sorted(detected)}")
        return detected

    print(f"  WARNING: CEMF auto-detection returned empty set.")
    print(f"  Falling back to default CEMF list: {sorted(_CEMF_FALLBACK)}")
    print(f"  Check your CSV sector column format.")
    return set(_CEMF_FALLBACK)

# ── 2. Number cleaning ────────────────────────────────────────────────────────
def _clean_number(val) -> float:
    s = str(val).strip().replace(",", "").replace('"', "").replace(" ", "")
    s = s.replace("(", "-").replace(")", "")
    try:
        return float(s)
    except ValueError:
        return 0.0

# ── 3. Load portfolio ─────────────────────────────────────────────────────────
def load_portfolio(csv_path: Path):
    """Returns (portfolio_df with ticker/valuation/weight columns, total_val)."""
    raw = pd.read_csv(csv_path, header=None, dtype=str)
    header_row = None
    for i, row in raw.iterrows():
        for v in row.values:
            s = str(v).lower()
            if "shares" in s and "investment" in s:
                header_row = i
                break
        if header_row is not None:
            break
    if header_row is None:
        raise ValueError(
            "Cannot find the header row in the CSV.\n"
            "Expected a column whose name contains both 'shares' and 'investment' "
            "(e.g. 'Shares Investment'). Verify the CSV is a standard NEPSE portfolio export."
        )

    df = pd.read_csv(csv_path, skiprows=header_row, dtype=str)
    df.columns = [c.strip() for c in df.columns]

    def _find_col(*keywords, require_all=False, optional=False):
        for col in df.columns:
            cl = col.lower()
            if require_all:
                if all(kw in cl for kw in keywords):
                    return col
            else:
                if any(kw in cl for kw in keywords):
                    return col
        if optional:
            return None
        sep = " AND " if require_all else " OR "
        kw_display = sep.join(f"'{k}'" for k in keywords)
        raise ValueError(
            f"Required column not found (expected a name containing {kw_display}).\n"
            f"Available columns: {list(df.columns)}"
        )

    ticker_col    = _find_col("shares", "investment", require_all=True)
    valuation_col = _find_col("valuation", "current val")
    listed_col    = _find_col("listed")

    rename = {ticker_col: "ticker", valuation_col: "valuation", listed_col: "listed"}
    df = df.rename(columns=rename)

    # Keep ALL sector/subsector columns (needed by detect_cemf_tickers)
    sector_cols = [c for c in df.columns if "sector" in c.lower()]
    keep = ["ticker", "valuation", "listed"] + sector_cols
    df = df[keep].copy()

    df["ticker"]    = df["ticker"].astype(str).str.strip().str.upper()
    df["listed"]    = df["listed"].astype(str).str.strip().str.upper()
    df["valuation"] = df["valuation"].apply(_clean_number)

    df = df[
        (df["listed"] == "YES") &
        (df["valuation"] > 0) &
        (df["ticker"].str.len() > 0) &
        (df["ticker"] != "NAN")
    ].copy().reset_index(drop=True)

    total_val    = df["valuation"].sum()
    df["weight"] = df["valuation"] / total_val

    weight_sum = df["weight"].sum()
    if abs(weight_sum - 1.0) > 0.001:
        print(f"  WARNING: Weights sum to {weight_sum:.6f} — renormalizing.")
        df["weight"] = df["weight"] / weight_sum

    print(f"  {len(df)} listed positions loaded")
    print(f"  Total portfolio value: {_npr(total_val)}\n")
    return df, total_val

# ── 4. Load returns ───────────────────────────────────────────────────────────
def load_returns(portfolio_df: pd.DataFrame, total_val: float, data_dir=None):
    """
    Loads price CSVs, aligns dates, forward-fills, computes daily returns.
    Detects CEMF tickers from sector column (falls back to hardcoded set).
    Uses dynamic lookback based on shortest available series.
    Returns (returns_df, weights_array, tickers_list, adjusted_value, not_on_sharesansar).
    """
    _data_dir   = Path(data_dir) if data_dir is not None else DATA_DIR
    _mf_index   = _data_dir / "NEPSE_MF_INDEX.csv"
    tickers_all = portfolio_df["ticker"].tolist()

    cemf_tickers_set = detect_cemf_tickers(portfolio_df)
    cemf_in_port     = [t for t in tickers_all if t in cemf_tickers_set]
    regular          = [t for t in tickers_all if t not in cemf_tickers_set]

    mf_series = None
    if _mf_index.exists():
        try:
            _mf = pd.read_csv(_mf_index, parse_dates=["Date"], index_col="Date")
            mf_series = _mf["Close"].sort_index()
        except Exception:
            print("  WARNING: Could not parse NEPSE_MF_INDEX.csv")
    else:
        print("  WARNING: NEPSE_MF_INDEX.csv not found — CEMF tickers will be excluded.")

    price_map          = {}
    not_on_sharesansar = []
    for t in regular:
        fpath = _data_dir / f"{t}.csv"
        if not fpath.exists():
            not_on_sharesansar.append(t)
            print(f"\033[91m  NOT ON SHARESANSAR: {t} — skipping. "
                  "Check the symbol manually on sharesansar.com.\033[0m")
            continue
        try:
            _df = pd.read_csv(fpath, parse_dates=["Date"], index_col="Date")
            s   = _df["Close"].sort_index()
            if len(s) >= LOOKBACK_DAYS:
                price_map[t] = s
            else:
                print(f"  WARNING: {t} has only {len(s)} rows (need {LOOKBACK_DAYS}) — skipping (thin data).")
        except Exception:
            not_on_sharesansar.append(t)
            print(f"\033[91m  NOT ON SHARESANSAR: {t} — skipping. "
                  "Check the symbol manually on sharesansar.com.\033[0m")

    if not price_map:
        raise RuntimeError(
            "No non-CEMF price data loaded. "
            "Ensure nepse_data/TICKER.csv files exist with Date and Close columns."
        )

    # All stocks in price_map passed the >= LOOKBACK_DAYS threshold.
    # This safety net only triggers in the extreme edge case where the threshold
    # was met but the aligned price matrix is still shorter than requested.
    min_rows           = min(len(s) for s in price_map.values())
    effective_lookback = min(LOOKBACK_DAYS, min_rows)
    if effective_lookback < LOOKBACK_DAYS:
        print(f"  WARNING: Lookback reduced to {effective_lookback} days "
              f"(all remaining stocks have fewer than {LOOKBACK_DAYS} rows).\n")

    price_df = pd.concat(price_map, axis=1).sort_index().ffill()
    min_cols = int(len(price_map) * 0.80)
    price_df = price_df.dropna(thresh=min_cols)
    ret_df   = price_df.pct_change().iloc[1:].fillna(0).tail(effective_lookback)

    if cemf_in_port:
        if mf_series is not None:
            mf_ret = mf_series.pct_change().reindex(ret_df.index).ffill().fillna(0)
            for cemf in cemf_in_port:
                noise = np.random.normal(0, 1e-5, len(ret_df))
                ret_df[cemf] = mf_ret.values + noise
        else:
            print(f"  WARNING: {len(cemf_in_port)} CEMF tickers excluded (no MF index available).")

    available = list(ret_df.columns)
    ordered   = [t for t in tickers_all if t in available]
    ret_df    = ret_df[ordered]

    port_sub           = portfolio_df[portfolio_df["ticker"].isin(ordered)].copy()
    adj_val            = port_sub["valuation"].sum()
    port_sub["weight"] = port_sub["valuation"] / adj_val
    weights            = port_sub.set_index("ticker")["weight"].reindex(ordered).values

    excluded_val = total_val - adj_val
    if excluded_val > 1:
        n_excl = len(tickers_all) - len(ordered)
        print(f"  NOTE: {_npr(excluded_val)} excluded "
              f"({n_excl} ticker(s) with insufficient data).")
        print(f"  Adjusted portfolio value: {_npr(adj_val)}\n")

    print(f"  returns.shape = {ret_df.shape}")
    return ret_df, weights, ordered, adj_val, not_on_sharesansar, cemf_in_port

# ── 5. Fit GARCH(1,1)-t ───────────────────────────────────────────────────────
def fit_garch(port_returns: np.ndarray):
    """Fit GARCH(1,1) with Student-t errors to the portfolio return series.
    Input is in decimal units; we scale ×100 for numerical stability."""
    am = arch_model(
        port_returns * 100,
        vol="Garch", p=1, q=1,
        mean="Constant", dist="t",
    )
    result = am.fit(disp="off")
    return result

# ── 6. GARCH simulation — 21-day paths ───────────────────────────────────────
def simulate_garch(result, portfolio_value: float) -> np.ndarray:
    """
    Simulate N_SIMS independent 21-day paths using fitted GARCH(1,1)-t parameters.
    All arithmetic is in decimal return units.
    Returns array of portfolio PnL in NPR (shape: N_SIMS,).
    """
    mu    = result.params["mu"]
    omega = result.params["omega"]
    alpha = result.params["alpha[1]"]
    beta  = result.params["beta[1]"]
    nu    = result.params["nu"]

    # Starting variance — from last fitted conditional volatility (% → decimal)
    cond_vol_arr = np.asarray(result.conditional_volatility)
    sigma2_0     = (cond_vol_arr[-1] / 100) ** 2

    sigma2      = np.full(N_SIMS, sigma2_0)
    cum_returns = np.ones(N_SIMS)

    # arch fits a *standardized* t(nu) with E[z²]=1.
    # scipy's t.rvs(df=nu) has variance nu/(nu-2), so we rescale.
    scale = sqrt(nu / (nu - 2)) if nu > 2 else 1.0

    for _ in range(HORIZON):
        z            = stats.t.rvs(df=nu, size=N_SIMS) / scale
        r_t          = (mu / 100) + np.sqrt(sigma2) * z
        cum_returns *= (1 + r_t)
        # omega in %² → divide by 10 000 to convert to decimal²
        sigma2 = omega / 10_000 + alpha * (r_t - mu / 100) ** 2 + beta * sigma2

    pnl = (cum_returns - 1) * portfolio_value
    return pnl

# ── 7. Benchmark VaRs ─────────────────────────────────────────────────────────
def compute_benchmarks(port_returns: np.ndarray, portfolio_value: float):
    """
    Returns (naive_var, hist_var_21).
    naive_var    — parametric Gaussian scaled by √21
    hist_var_21  — empirical 21-day rolling windows from the 280-day history
    """
    daily_vol = port_returns.std()
    daily_mu  = port_returns.mean()
    z_99      = stats.norm.ppf(0.01)
    naive_var = -(daily_mu * HORIZON + z_99 * daily_vol * sqrt(HORIZON)) * portfolio_value

    n = len(port_returns)
    windows = [
        np.prod(1 + port_returns[i : i + HORIZON]) - 1
        for i in range(n - HORIZON + 1)
    ]
    hist_var_21 = -np.percentile(windows, 1.0) * portfolio_value

    return naive_var, hist_var_21

# ── 8. Component VaR (hybrid: daily parametric → GARCH-scaled 21d) ───────────
def compute_component_var(returns: pd.DataFrame, weights: np.ndarray,
                          portfolio_value: float, garch_var: float):
    """
    Step 1 — daily parametric component VaR with Ledoit-Wolf covariance.
    Step 2 — scale each component to 21-day GARCH-adjusted VaR.
    Returns (comp_var_21d, pct_share, daily_param_var).
    comp_var_21d values are negative (losses), matching nepse_var_model.py convention.
    """
    lw = LedoitWolf()
    lw.fit(returns.values)
    cov_shrunk = lw.covariance_

    port_vol    = np.sqrt(weights @ cov_shrunk @ weights)
    z_99        = stats.norm.ppf(0.01)                          # ≈ -2.326
    marginal    = z_99 * (cov_shrunk @ weights) / port_vol
    comp_var_1d = weights * marginal * portfolio_value          # negative (losses)

    daily_param_var = -comp_var_1d.sum()                        # positive scalar
    garch_scale     = garch_var / (daily_param_var * sqrt(HORIZON))
    comp_var_21d    = comp_var_1d * sqrt(HORIZON) * garch_scale # negative (losses)

    total     = comp_var_21d.sum()                              # negative
    pct_share = comp_var_21d / total * 100 if total != 0 else np.zeros_like(comp_var_21d)

    return comp_var_21d, pct_share, daily_param_var

# ── 9. Print report ───────────────────────────────────────────────────────────
def print_report(result, pnl, naive_var, hist_var_21,
                 portfolio_value: float, n_obs: int, daily_var_input: float,
                 comp_data=None):
    mu    = result.params["mu"]
    omega = result.params["omega"]
    alpha = result.params["alpha[1]"]
    beta  = result.params["beta[1]"]
    nu    = result.params["nu"]

    persistence  = alpha + beta
    long_run_vol = sqrt(omega / (1 - persistence)) / 100 if persistence < 1 else float("inf")
    current_vol  = float(np.asarray(result.conditional_volatility)[-1]) / 100
    half_life    = log(0.5) / log(persistence) if 0 < persistence < 1 else float("inf")

    garch_var = -np.percentile(pnl, 1.0)
    tail_mask = pnl <= -garch_var
    es_garch  = float(-pnl[tail_mask].mean()) if tail_mask.any() else garch_var

    W   = 68
    sep = "─" * W
    dbl = "═" * W

    # ─────────────────────────────────────────────────────────────────────────
    # Section 1 — GARCH Model Summary
    # ─────────────────────────────────────────────────────────────────────────
    print(f"\n{dbl}")
    print("  NEPSE PORTFOLIO GARCH(1,1)-t VaR MODEL")
    print(f"{dbl}")
    print(f"  Portfolio value      : {_npr(portfolio_value)}")
    print(f"  Observations used    : {n_obs}")
    print(sep)
    print("  FITTED PARAMETERS")
    print(sep)
    print(f"  mu    (daily mean %)  : {mu:>12.6f}")
    print(f"  omega                 : {omega:>12.6f}")
    print(f"  alpha (shock)         : {alpha:>12.6f}")
    print(f"  beta  (persistence)   : {beta:>12.6f}")
    print(f"  nu    (tail d.f.)     : {nu:>12.4f}")
    print(sep)
    print(f"  Persistence (α+β)     : {persistence:>12.6f}")
    if long_run_vol != float("inf"):
        print(f"  Long-run daily vol    : {long_run_vol*100:>11.4f}%")
    print(f"  Current cond. vol     : {current_vol*100:>11.4f}%")
    if half_life != float("inf"):
        print(f"  Vol shock half-life   : {half_life:>11.1f} days")

    if persistence >= 0.999:
        print(f"\n  ⚠  WARNING: Persistence ≥ 0.999 — process is near-integrated.")
        print(f"     Variance may not mean-revert; 21-day VaR estimates may be unreliable.")
    if nu < 3:
        print(f"\n  ⚠  WARNING: nu = {nu:.2f} < 3 — degrees of freedom too low for finite variance.")

    # ─────────────────────────────────────────────────────────────────────────
    # Section 2 — Plain English interpretation
    # ─────────────────────────────────────────────────────────────────────────
    print(f"\n{dbl}")
    print("  PARAMETER INTERPRETATION")
    print(f"{dbl}")

    if alpha > 0.15:
        react = "highly reactive"
    elif alpha > 0.08:
        react = "moderately reactive"
    else:
        react = "relatively slow to react"

    print(f"  Alpha = {alpha:.4f}  →  Shock reactivity")
    print(f"    Volatility is {react} to daily return shocks on NEPSE.")
    print(f"    A large move today scales tomorrow's forecast variance by +{alpha*100:.1f}× that shock².")

    print()
    if beta > 0.85:
        persist_desc = "highly persistent — volatility clusters can last many trading days"
    elif beta > 0.70:
        persist_desc = "moderately persistent — clusters typically span one to two weeks"
    else:
        persist_desc = "low persistence — volatility reverts to the long-run mean quickly"
    hl_str = f"~{half_life:.0f}" if half_life != float("inf") else "∞"
    print(f"  Beta = {beta:.4f}  →  Persistence")
    print(f"    {persist_desc.capitalize()}.")
    print(f"    Shocks take {hl_str} trading days to decay to half their initial impact.")

    print()
    if nu < 5:
        tail_desc = "very fat tails — extreme moves far more likely than a normal distribution predicts"
    elif nu < 10:
        tail_desc = "fat tails — heavier than normal, typical for emerging/frontier markets"
    else:
        tail_desc = "moderately fat tails — approaching normal distribution territory"
    print(f"  Nu = {nu:.2f}  →  Student-t tail fatness")
    print(f"    {tail_desc.capitalize()}.")
    print("    A normal-distribution VaR would underestimate tail risk on NEPSE.")

    if persistence > 0.95:
        print()
        print(f"  Regime risk:  Persistence = {persistence:.4f} > 0.95")
        print("    Once NEPSE volatility spikes, it tends to stay elevated for weeks.")
        print("    This self-reinforcing behaviour is consistent with volatility regimes.")

    # ─────────────────────────────────────────────────────────────────────────
    # Section 3 — 21-Day VaR Comparison
    # ─────────────────────────────────────────────────────────────────────────
    print(f"\n{dbl}")
    print(f"  21-DAY VaR COMPARISON  (99% Confidence, {HORIZON}-Day Horizon)")
    print(f"{dbl}")
    print(f"  {'Method':<26}  {'VaR (NPR)':>18}  {'VaR (%)':>8}  {'vs GARCH':>10}")
    print(sep)

    rows = [
        ("GARCH(1,1)-t",        garch_var),
        ("Naive sqrt(21)",       naive_var),
        ("Historical (21-day)",  hist_var_21),
        ("ES / CVaR  (GARCH)",   es_garch),
    ]
    for name, val in rows:
        pct = val / portfolio_value * 100
        if name == "GARCH(1,1)-t":
            vs = "      —"
        else:
            vs = f"{val/garch_var:>8.2f}×"
        print(f"  {name:<26}  {_npr(val):>18}  {pct:>7.3f}%  {vs:>10}")

    if daily_var_input > 0:
        scale = garch_var / daily_var_input
        print(sep)
        print(f"  {'Daily VaR (user input)':<26}  {_npr(daily_var_input):>18}   1-day ref")
        print(f"  {'21d / 1d ratio':<26}  {scale:>18.2f}×  (naïve √21 = {sqrt(HORIZON):.2f}×)")

    # ─────────────────────────────────────────────────────────────────────────
    # Section 4 — Risk interpretation
    # ─────────────────────────────────────────────────────────────────────────
    print(f"\n{dbl}")
    print("  RISK INTERPRETATION")
    print(f"{dbl}")

    garch_pct = garch_var / portfolio_value * 100
    es_pct    = es_garch  / portfolio_value * 100
    regime    = "stressed" if current_vol > long_run_vol else "calm"
    dir_word  = "above" if current_vol > long_run_vol else "below"
    hi_lo     = "higher" if garch_var > naive_var else "lower"
    diff_pct  = abs(garch_var - naive_var) / naive_var * 100 if naive_var != 0 else 0.0
    lr_str    = f"{long_run_vol*100:.3f}%" if long_run_vol != float("inf") else "N/A"

    print(f"""
  Over any 21-trading-day period (~1 calendar month), the GARCH(1,1)-t
  model estimates a 1% probability of the portfolio losing more than
  {_npr(garch_var)} ({garch_pct:.2f}% of NAV).

  If that worst-1% scenario occurs, the expected average loss
  (Expected Shortfall / CVaR) is {_npr(es_garch)} ({es_pct:.2f}% of NAV).

  The model accounts for two features absent from simpler approaches:
  (1) Volatility clustering — today's turbulence predicts tomorrow's.
      Persistence = {persistence:.4f} means NEPSE shock effects linger for days.
  (2) Fat tails — Student-t (ν={nu:.1f}) gives more probability to extreme
      moves than a normal distribution, which is critical for NEPSE.

  Current conditional volatility ({current_vol*100:.3f}%/day) is {dir_word} the
  long-run average ({lr_str}), so the 21-day forecast starts from a
  {regime} volatility regime.

  The GARCH VaR is {hi_lo} than the naïve √21-scaled parametric estimate
  by {diff_pct:.1f}%. The GARCH number is more trustworthy because it
  conditions on where volatility actually is today, not just the
  unconditional average across the full historical window.
    """.strip())
    # ─────────────────────────────────────────────────────────────────────────
    # Section 5 — Component VaR
    # ─────────────────────────────────────────────────────────────────────────
    if comp_data is not None:
        comp_var_21d, pct_share, tickers_list, w_arr = comp_data
        print(f"\n{dbl}")
        print("  COMPONENT VaR BREAKDOWN  (21-Day GARCH-Adjusted, 99%)")
        print(f"{dbl}")
        print(f"  {'Ticker':<10}  {'Weight':>7}  {'Comp VaR 21d (NPR)':>22}  {'Risk Share':>10}")
        print(sep)
        for i, ticker in enumerate(tickers_list):
            print(f"  {ticker:<10}  {w_arr[i]*100:>6.2f}%  "
                  f"NPR {comp_var_21d[i]:>19,.0f}  {pct_share[i]:>9.2f}%")
        print(sep)
        print(f"  {'TOTAL':<10}  {'100.00':>6}%  "
              f"NPR {comp_var_21d.sum():>19,.0f}  {'100.00':>9}%")

    print(f"\n{dbl}\n")

    return garch_var, es_garch

# ── 10. Plot ──────────────────────────────────────────────────────────────────
def plot_results(result, pnl, garch_var, es_garch, naive_var, hist_var_21,
                 portfolio_value: float, returns_index,
                 comp_var_21d=None, tickers=None, today=None):
    alpha_p      = result.params["alpha[1]"]
    beta_p       = result.params["beta[1]"]
    omega_p      = result.params["omega"]
    persistence  = alpha_p + beta_p
    long_run_vol = (
        sqrt(omega_p / (1 - persistence)) / 100
        if persistence < 1 else None
    )
    current_vol = float(np.asarray(result.conditional_volatility)[-1]) / 100

    fig = plt.figure(figsize=(20, 14))
    fig.patch.set_facecolor("#0e1117")
    gs  = gridspec.GridSpec(2, 4, figure=fig)

    npr_fmt = FuncFormatter(_npr_ax)
    c = {
        "garch": "#81c784",
        "es":    "#f06292",
        "naive": "#ffb74d",
        "hist":  "#4fc3f7",
        "vol":   "#4fc3f7",
    }

    # ── Panel 1: Simulated 21-day PnL distribution (row 0, cols 0-1) ─────────
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.set_facecolor("#1a1d27")

    # Clip display range to [0.05th, 99.9th] percentile to exclude extreme outlier
    # paths that blow up the x-axis (GARCH t-fat-tails can produce rare +2000Cr paths).
    # VaR/ES are computed from the full distribution; only the histogram is clipped.
    p_lo  = np.percentile(pnl, 0.05)
    p_hi  = np.percentile(pnl, 99.9)
    pnl_v = pnl[(pnl >= p_lo) & (pnl <= p_hi)]

    _, bins, patches = ax1.hist(pnl_v, bins=100, color=c["garch"],
                                alpha=0.65, edgecolor="none")
    for patch, left in zip(patches, bins[:-1]):
        if left <= -garch_var:
            patch.set_facecolor("#ef5350")
            patch.set_alpha(0.9)

    ax1.axvline(-garch_var,   color=c["garch"], lw=2,   ls="--",
                label=f"GARCH VaR  {_npr(garch_var)}")
    ax1.axvline(-es_garch,    color=c["es"],    lw=2,   ls="-",
                label=f"ES (CVaR)  {_npr(es_garch)}")
    ax1.axvline(-naive_var,   color=c["naive"], lw=1.5, ls=":",
                label=f"Naive √21  {_npr(naive_var)}")
    ax1.axvline(-hist_var_21, color=c["hist"],  lw=1.5, ls=":",
                label=f"Hist 21d   {_npr(hist_var_21)}")

    ax1.set_title("GARCH(1,1)-t Simulated 21-Day PnL Distribution",
                  color="white", fontsize=11, pad=10)
    ax1.set_xlabel("Portfolio PnL (NPR)", color="#cccccc")
    ax1.set_ylabel("Frequency", color="#cccccc")
    ax1.xaxis.set_major_formatter(npr_fmt)
    ax1.tick_params(colors="#aaaaaa")
    ax1.tick_params(axis="x", rotation=15)
    leg1 = ax1.legend(framealpha=0.2, labelcolor="white", fontsize=8)
    leg1.get_frame().set_edgecolor("#555555")

    # ── Panel 2: Conditional volatility over time (row 0, col 2) ─────────────
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor("#1a1d27")

    cond_vol = np.asarray(result.conditional_volatility) / 100
    n        = min(len(cond_vol), len(returns_index))
    dates    = pd.to_datetime(returns_index[-n:])
    cond_vol = cond_vol[-n:]

    ax2.plot(dates, cond_vol * 100, color=c["vol"], lw=1.2,
             label="Conditional vol")
    if long_run_vol is not None:
        ax2.axhline(long_run_vol * 100, color=c["naive"], lw=1.5, ls="--",
                    label=f"Long-run  {long_run_vol*100:.3f}%/day")
    ax2.axhline(current_vol * 100, color=c["es"], lw=1.5, ls="-.",
                label=f"Current   {current_vol*100:.3f}%/day")

    ax2.set_title("GARCH Conditional Volatility (280-Day History)",
                  color="white", fontsize=11, pad=10)
    ax2.set_xlabel("Date", color="#cccccc")
    ax2.set_ylabel("Daily Volatility (%)", color="#cccccc")
    ax2.tick_params(colors="#aaaaaa")
    ax2.tick_params(axis="x", rotation=45, labelsize=8)
    for lbl in ax2.get_xticklabels():
        lbl.set_ha("right")
    leg2 = ax2.legend(framealpha=0.2, labelcolor="white", fontsize=8)
    leg2.get_frame().set_edgecolor("#555555")

    # ── Panel 3: VaR method comparison bar (row 0, col 3) ────────────────────
    ax3 = fig.add_subplot(gs[0, 3])
    ax3.set_facecolor("#1a1d27")

    labels  = ["GARCH(1,1)-t", "Naive √21", "Hist 21d", "ES (CVaR)"]
    values  = [garch_var, naive_var, hist_var_21, es_garch]
    bcolors = [c["garch"], c["naive"], c["hist"], c["es"]]
    bars    = ax3.bar(labels, values, color=bcolors, edgecolor="none", alpha=0.85)
    y_nudge = max(values) * 0.015
    for bar, val in zip(bars, values):
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + y_nudge,
            _npr(val),
            ha="center", va="bottom", color="white", fontsize=7.5,
        )
    ax3.set_title("21-Day VaR Method Comparison (99%)",
                  color="white", fontsize=11, pad=10)
    ax3.set_ylabel("VaR (NPR)", color="#cccccc")
    ax3.yaxis.set_major_formatter(npr_fmt)
    ax3.tick_params(colors="#aaaaaa")
    ax3.tick_params(axis="x", labelsize=8)

    # ── Panel 4: Component VaR — horizontal bar (row 1, cols 0-1) ────────────
    ax4 = fig.add_subplot(gs[1, :2])
    ax4.set_facecolor("#1a1d27")
    top_n = 20

    if comp_var_21d is not None and tickers is not None:
        abs_comp = np.abs(comp_var_21d)
        sort_idx = np.argsort(abs_comp)[::-1]
        top_n    = min(20, len(tickers))
        idx_plot = sort_idx[:top_n]
        t_labels = [tickers[i] for i in idx_plot]
        v_plot   = [abs_comp[i] for i in idx_plot]
        palette  = plt.cm.tab20(np.linspace(0, 1, top_n))
        y_pos    = np.arange(top_n)
        ax4.barh(y_pos, v_plot, color=palette, edgecolor="none", alpha=0.85)
        ax4.set_yticks(y_pos)
        ax4.set_yticklabels(t_labels, color="#cccccc", fontsize=8)
        ax4.xaxis.set_major_formatter(npr_fmt)
        ax4.tick_params(colors="#aaaaaa", axis="x", labelsize=7)
        ax4.tick_params(axis="x", rotation=15)
        ax4.invert_yaxis()

    ax4.set_title(
        f"Component VaR by Asset — 21-Day GARCH-Adjusted\n(Top {top_n} by |VaR|, 99%)",
        color="white", fontsize=11, pad=10,
    )
    ax4.set_xlabel("Component VaR (NPR)", color="#cccccc", fontsize=9)

    # ── Panel 5: Component VaR donut pie (row 1, cols 2-3) ───────────────────
    ax5 = fig.add_subplot(gs[1, 2:])
    ax5.set_facecolor("#1a1d27")

    if comp_var_21d is not None and tickers is not None:
        abs_comp  = np.abs(comp_var_21d)
        sort_idx  = np.argsort(abs_comp)[::-1]
        top12_idx = sort_idx[:12]
        rest_idx  = sort_idx[12:]
        pie_labels = [tickers[i] for i in top12_idx]
        pie_values = list(abs_comp[top12_idx])
        if len(rest_idx) > 0:
            pie_labels.append("Others")
            pie_values.append(float(abs_comp[rest_idx].sum()))
        n_slices  = len(pie_labels)
        pie_colors = sns.color_palette("muted", n_slices)
        wedges, texts, autotexts = ax5.pie(
            pie_values,
            labels=pie_labels,
            colors=pie_colors,
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops=dict(width=0.5),
            pctdistance=0.75,
            textprops=dict(color="white", fontsize=8),
        )
        for at in autotexts:
            at.set_fontsize(7)

    ax5.set_title("Component VaR Share — Donut (Top 12 + Others, 99%)",
                  color="white", fontsize=11, pad=10)

    # ── Summary text box ──────────────────────────────────────────────────────
    lr_vol_str = f"{long_run_vol*100:.3f}%" if long_run_vol is not None else "N/A"
    if comp_var_21d is not None and tickers is not None:
        top_idx    = int(np.argmax(np.abs(comp_var_21d)))
        top_ticker = tickers[top_idx]
        top_share  = float(np.abs(comp_var_21d[top_idx]) / np.sum(np.abs(comp_var_21d)) * 100)
    else:
        top_ticker, top_share = "N/A", 0.0
    if long_run_vol is not None and long_run_vol > 0:
        vol_diff_pct = (long_run_vol - current_vol) / long_run_vol * 100
        vol_dir      = "below" if vol_diff_pct >= 0 else "above"
        vol_diff_str = f"{abs(vol_diff_pct):.1f}% {vol_dir} long-run avg"
    else:
        vol_diff_str = "N/A vs long-run avg"
    garch_vs_naive_pct = (garch_var - naive_var) / naive_var * 100
    garch_vs_naive_dir = "higher" if garch_vs_naive_pct >= 0 else "lower"
    garch_vs_naive_str = f"{abs(garch_vs_naive_pct):.1f}% {garch_vs_naive_dir} than naïve √21 scaling"

    summary_text = (
        f"Portfolio: {_npr(portfolio_value)}   |   "
        f"GARCH VaR (99%, 21d): {_npr(garch_var)} ({garch_var/portfolio_value*100:.2f}%)   |   "
        f"ES/CVaR: {_npr(es_garch)} ({es_garch/portfolio_value*100:.2f}%)   |   "
        f"Persistence: {persistence:.4f}   |   "
        f"Current vol: {current_vol*100:.3f}%/day   |   "
        f"Long-run vol: {lr_vol_str}/day   |   "
        f"Top risk: {top_ticker} ({top_share:.1f}%)\n"
        f"Regime: Current vol is {vol_diff_str} — GARCH VaR is {garch_vs_naive_str}."
    )
    fig.text(
        0.5, 0.02, summary_text,
        ha="center", va="bottom",
        color="#cccccc", fontsize=8,
        fontfamily="monospace",
        bbox=dict(facecolor="#1a1d27", edgecolor="#444444",
                  boxstyle="round,pad=0.4", alpha=0.8),
    )

    plt.suptitle(
        "NEPSE Portfolio GARCH(1,1)-t  —  21-Day 99% VaR Analysis",
        color="white", fontsize=14, fontweight="bold", y=0.98,
    )
    plt.subplots_adjust(top=0.92, hspace=0.4, wspace=0.4, bottom=0.12)

    _today = today or date.today().strftime("%Y%m%d")
    output_path = _SCRIPT_DIR / f"nepse_var_garch_{_today}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"Plot saved → {output_path}")
    return fig

# ── Main entry point ──────────────────────────────────────────────────────────
def run_garch_model(daily_parametric_var=None, portfolio_csv=None,
                    data_dir=None, skip_data_pipeline=False,
                    daily_hist_var=None, daily_mc_var=None, daily_es_var=None,
                    standalone=False):
    """
    Main entry point for GARCH VaR model.
    Can be called from nepse_var_model.py or run standalone.

    If daily_parametric_var is provided, skip the input() prompt and use that
    value directly.  If portfolio_csv is provided, skip CSV auto-detection.
    If data_dir is provided, use that instead of the default nepse_data/.
    skip_data_pipeline is accepted for API compatibility but is a no-op here
    (nepse_var_garch.py has no data-download step).
    """
    sep = "═" * 68
    print(f"\n{sep}")
    print("  NEPSE GARCH(1,1)-t VaR  (21-day, 99%)")
    print(f"{sep}\n")

    today     = date.today().strftime("%Y%m%d")
    _data_dir = Path(data_dir) if data_dir is not None else DATA_DIR

    if portfolio_csv is not None:
        csv_path = Path(portfolio_csv)
        print(f"Portfolio file: {csv_path.name}\n")
    else:
        print("Detecting portfolio CSV …")
        csv_path = find_portfolio_csv()

    print("Loading portfolio …")
    portfolio_df, total_val = load_portfolio(csv_path)
    initial_total_val = total_val

    print(f"Loading NEPSE price data from {_data_dir} …")
    ret_df, weights, tickers, adj_val, not_on_sharesansar, cemf_in_model = load_returns(
        portfolio_df, total_val, data_dir=_data_dir
    )
    print(f"  {len(ret_df)} trading days loaded  "
          f"({ret_df.index[0].date()} → {ret_df.index[-1].date()})")
    print(f"  {len(tickers)} tickers in return matrix\n")

    # PORTFOLIO DETECTED summary
    W = 66
    print(f"\n{'═'*W}")
    print("  PORTFOLIO DETECTED")
    print(f"{'═'*W}")
    print(f"  File              : {csv_path.name}")
    print(f"  Portfolio value   : {_npr(initial_total_val)}")
    if adj_val != initial_total_val:
        print(f"  Adjusted value    : {_npr(adj_val)}")
    print(f"  Tickers in model  : {len(tickers)}")
    print(f"  Lookback window   : {ret_df.index[0].date()}  →  {ret_df.index[-1].date()}")
    if cemf_in_model:
        print(f"  CEMF (MF proxy)   : {', '.join(sorted(cemf_in_model))}")
    if not_on_sharesansar:
        print(f"  Not on ShareSansar: {', '.join(sorted(not_on_sharesansar))}")
    print(f"{'═'*W}\n")

    portfolio_value = adj_val
    port_returns    = ret_df.values @ weights
    n_obs           = len(port_returns)

    if daily_parametric_var is not None and daily_parametric_var > 0:
        daily_var_input = daily_parametric_var
        print(f"  Daily parametric VaR (passed automatically): "
              f"NPR {daily_var_input:,.0f}")
    elif standalone:
        print("Enter daily 99% parametric VaR from nepse_var_model.py")
        print("(NPR, e.g. 17130000 — or press Enter to skip): ", end="", flush=True)
        try:
            raw_inp = input().strip()
            daily_var_input = float(raw_inp) if raw_inp else 0.0
        except (ValueError, EOFError):
            daily_var_input = 0.0
    else:
        daily_var_input = 0.0

    print("\nFitting GARCH(1,1)-t to portfolio returns …")
    result = fit_garch(port_returns)
    print("  Done.\n")

    print(f"Simulating {N_SIMS:,} paths × {HORIZON} days …")
    pnl = simulate_garch(result, portfolio_value)
    print("  Done.\n")

    naive_var, hist_var_21 = compute_benchmarks(port_returns, portfolio_value)

    # Component VaR needs garch_var, so derive it from pnl first
    garch_var_scalar = float(-np.percentile(pnl, 1.0))

    print("Computing component VaR (Ledoit-Wolf shrinkage) …")
    comp_var_21d, pct_share, daily_param_var = compute_component_var(
        ret_df, weights, portfolio_value, garch_var_scalar,
    )
    print("  Done.\n")

    garch_var, es_garch = print_report(
        result, pnl, naive_var, hist_var_21,
        portfolio_value, n_obs, daily_var_input,
        comp_data=(comp_var_21d, pct_share, tickers, weights),
    )

    _al = result.params["alpha[1]"]
    _be = result.params["beta[1]"]
    _om = result.params["omega"]
    _ps = _al + _be
    long_run_vol = sqrt(_om / (1 - _ps)) / 100 if _ps < 1 else None
    current_vol  = float(np.asarray(result.conditional_volatility)[-1]) / 100
    half_life    = log(0.5) / log(_ps) if 0 < _ps < 1 else float("inf")

    print("Generating plot …")
    fig = plot_results(
        result, pnl, garch_var, es_garch, naive_var, hist_var_21,
        portfolio_value, ret_df.index,
        comp_var_21d=comp_var_21d, tickers=tickers, today=today,
    )

    summary_fig = build_summary_page(
        report_date=today,
        portfolio_value=total_val,
        adjusted_value=portfolio_value,
        excluded_value=float(total_val - portfolio_value),
        n_positions=len(tickers),
        date_start=str(ret_df.index[0].date()),
        date_end=str(ret_df.index[-1].date()),
        daily_var_results={
            "parametric":         daily_var_input,
            "historical":         daily_hist_var if daily_hist_var is not None else hist_var_21,
            "monte_carlo":        daily_mc_var   if daily_mc_var   is not None else naive_var,
            "expected_shortfall": daily_es_var   if daily_es_var   is not None else es_garch,
        },
        garch_var_results={"garch": garch_var,
                           "naive": naive_var,
                           "hist":  hist_var_21,
                           "es":    es_garch},
        garch_params={
            "mu":          result.params["mu"],
            "omega":       result.params["omega"],
            "alpha":       result.params["alpha[1]"],
            "beta":        result.params["beta[1]"],
            "nu":          result.params["nu"],
            "long_run_vol": long_run_vol,
            "current_vol": current_vol,
            "half_life":   half_life,
        },
        comp_tickers=tickers,
        comp_var_21d=comp_var_21d,
        weights=weights,
    )
    garch_data = {
        "params": {
            "mu":    float(result.params["mu"]),
            "omega": float(result.params["omega"]),
            "alpha": float(_al),
            "beta":  float(_be),
            "nu":    float(result.params["nu"]),
        },
        "derived": {
            "persistence":  float(_ps),
            "long_run_vol": float(long_run_vol) if long_run_vol is not None else None,
            "current_vol":  float(current_vol),
            "half_life":    float(half_life),
        },
        "var_results": {
            "garch": float(garch_var),
            "naive": float(naive_var),
            "hist":  float(hist_var_21),
            "es":    float(es_garch),
        },
        "comp_var_21d":    [float(x) for x in comp_var_21d],
        "pct_share":       [float(x) for x in pct_share],
        "tickers":         list(tickers),
        "weights":         [float(x) for x in weights],
        "n_obs":           int(n_obs),
        "portfolio_value": float(portfolio_value),
        "daily_var_input": float(daily_var_input),
        "n_sims":          N_SIMS,
    }
    return fig, summary_fig, garch_data


def build_summary_page(
    report_date, portfolio_value, adjusted_value,
    excluded_value, n_positions, date_start, date_end,
    daily_var_results, garch_var_results, garch_params,
    comp_tickers, comp_var_21d, weights,
):
    fig = plt.figure(figsize=(20, 14))
    fig.patch.set_facecolor("#0e1117")

    TEAL  = "#1F9E7A"
    WHITE = "#FFFFFF"
    GREY  = "#CCCCCC"
    DREY  = "#888888"
    MONO  = "monospace"
    SANS  = "DejaVu Sans"
    LX    = 0.05   # left column x origin
    RX    = 0.55   # right column x origin

    def T(x, y, s, color=GREY, size=8.5, font=MONO, bold=False):
        fig.text(x, y, s, color=color, fontsize=size, fontfamily=font,
                 va="top", ha="left", fontweight="bold" if bold else "normal")

    # Pre-compute all GARCH-derived values used in both columns
    al = garch_params.get("alpha", 0);  be = garch_params.get("beta", 0)
    nu = garch_params.get("nu", 4);     lr = garch_params.get("long_run_vol") or 0
    cv = garch_params.get("current_vol", 0) or 0;  hl = garch_params.get("half_life", 0) or 0
    ps = al + be
    react = ("highly reactive" if al > 0.15 else
             "moderately reactive" if al > 0.08 else "slow to react")
    pdesc = ("highly persistent — clusters span weeks" if be > 0.85 else
             "moderately persistent" if be > 0.70 else "low persistence")
    tdesc = ("very fat tails — extreme moves far more likely" if nu < 5 else
             "fat tails — heavier than normal" if nu < 10 else "moderately fat tails")
    gv_r     = garch_var_results.get("garch", 0)
    es_r     = garch_var_results.get("es",    0)
    naive_r  = garch_var_results.get("naive", 1) or 1
    gv_pct   = gv_r / adjusted_value * 100 if adjusted_value else 0
    es_pct   = es_r / adjusted_value * 100 if adjusted_value else 0
    lr_str   = f"{lr*100:.3f}%/day" if lr else "N/A"
    dir_word = "above" if cv > lr else "below"
    diff_pct = abs(gv_r - naive_r) / naive_r * 100 if naive_r else 0
    hi_lo    = "higher" if gv_r > naive_r else "lower"
    regime   = "stressed" if cv > lr else "calm"

    # ── Header (full width) ───────────────────────────────────────────────────
    T(LX, 0.97, "NEPSE PORTFOLIO RISK REPORT", WHITE, 17, SANS, True)
    T(LX, 0.93,
      f"Date: {report_date}   |   Confidence: 99%   |   "
      f"Lookback: {LOOKBACK_DAYS} trading days   |   "
      "Data: ShareSansar   |   Model: GARCH(1,1)-t + Parametric",
      GREY, 9, MONO)
    fig.add_artist(plt.Line2D([0.04, 0.96], [0.905, 0.905],
                              transform=fig.transFigure, color="#333333", lw=0.8))

    # ── LEFT COLUMN: portfolio summary + VaR tables + component VaR ───────────

    # 1. Portfolio Summary
    y = 0.882
    T(LX, y, "PORTFOLIO SUMMARY", TEAL, 9.5, SANS, True);  y -= 0.028
    ex_pct = excluded_value / portfolio_value * 100 if portfolio_value else 0
    for label, val in [
        ("Total portfolio value",    _npr(portfolio_value)),
        ("Excluded (unlisted/thin)", f"{_npr(excluded_value)}  ({ex_pct:.1f}%)"),
        ("Adjusted portfolio value", _npr(adjusted_value)),
        ("Positions in model",       f"{n_positions} stocks"),
        ("Lookback window",          f"{date_start}  to  {date_end}"),
    ]:
        T(LX,       y, label, GREY,  8.5, SANS)
        T(LX+0.17,  y, val,   WHITE, 8.5, MONO)
        y -= 0.024

    # 2. Daily VaR Table
    y -= 0.014
    T(LX, y, "DAILY VaR SUMMARY  (99%, 1-Day)", TEAL, 9.5, SANS, True);  y -= 0.026
    for h, x in zip(["Method", "VaR (NPR)", "VaR (%)"],
                    [LX, LX+0.13, LX+0.23]):
        T(x, y, h, DREY, 8, SANS)
    y -= 0.022
    for name, key in [("Parametric", "parametric"), ("Historical", "historical"),
                      ("Monte Carlo", "monte_carlo"), ("ES / CVaR", "expected_shortfall")]:
        v   = daily_var_results.get(key, 0)
        pct = v / adjusted_value * 100 if adjusted_value else 0
        T(LX,      y, name,          GREY,  8.5, SANS)
        T(LX+0.13, y, _npr(v),       WHITE, 8.5, MONO)
        T(LX+0.23, y, f"{pct:.3f}%", WHITE, 8.5, MONO)
        y -= 0.022

    # 3. 21-Day GARCH VaR Table
    y -= 0.014
    T(LX, y, "21-DAY GARCH VaR  (99%, 21-Day)", TEAL, 9.5, SANS, True);  y -= 0.026
    for h, x in zip(["Method", "VaR (NPR)", "VaR (%)", "vs GARCH"],
                    [LX, LX+0.13, LX+0.23, LX+0.30]):
        T(x, y, h, DREY, 8, SANS)
    y -= 0.022
    gv = garch_var_results.get("garch", 1) or 1
    for name, key, vs in [("GARCH(1,1)-t", "garch", "—"), ("Naive sqrt(21)", "naive", None),
                           ("Historical (21-day)", "hist", None), ("ES / CVaR", "es", None)]:
        v   = garch_var_results.get(key, 0)
        pct = v / adjusted_value * 100 if adjusted_value else 0
        T(LX,      y, name,                         GREY,  8.5, SANS)
        T(LX+0.13, y, _npr(v),                      WHITE, 8.5, MONO)
        T(LX+0.23, y, f"{pct:.3f}%",                WHITE, 8.5, MONO)
        T(LX+0.30, y, vs if vs else f"{v/gv:.2f}×", WHITE, 8.5, MONO)
        y -= 0.022

    # 4. Top 10 Component VaR Table
    y -= 0.016
    T(LX, y, "TOP 10 COMPONENT VaR  (21-Day GARCH-Adjusted, 99%)", TEAL, 9.5, SANS, True)
    y -= 0.026
    for h, x in zip(["Rank", "Ticker", "Weight", "Comp VaR (NPR)", "Risk Share"],
                    [LX, LX+0.05, LX+0.12, LX+0.21, LX+0.33]):
        T(x, y, h, DREY, 8, SANS)
    y -= 0.022
    abs_cv   = np.abs(comp_var_21d)
    total_cv = abs_cv.sum()
    for rank, idx in enumerate(np.argsort(abs_cv)[::-1][:10], 1):
        rc = WHITE if rank <= 3 else GREY
        T(LX,      y, str(rank),                          rc, 8.5, MONO)
        T(LX+0.05, y, comp_tickers[idx],                  rc, 8.5, MONO)
        T(LX+0.12, y, f"{weights[idx]*100:.2f}%",         rc, 8.5, MONO)
        T(LX+0.21, y, _npr(abs_cv[idx]),                  rc, 8.5, MONO)
        T(LX+0.33, y, f"{abs_cv[idx]/total_cv*100:.2f}%", rc, 8.5, MONO)
        y -= 0.022
    T(LX,      y, "TOTAL",        TEAL, 8.5, MONO, True)
    T(LX+0.21, y, _npr(total_cv), TEAL, 8.5, MONO)
    T(LX+0.33, y, "100.00%",      TEAL, 8.5, MONO)

    # ── RIGHT COLUMN: GARCH parameters + interpretations ──────────────────────

    # 5. GARCH Parameters Table
    ry = 0.882
    T(RX, ry, "GARCH(1,1)-t PARAMETERS", TEAL, 9.5, SANS, True);  ry -= 0.026
    for h, x in zip(["Parameter", "Value", "Interpretation"],
                    [RX, RX+0.12, RX+0.22]):
        T(x, ry, h, DREY, 8, SANS)
    ry -= 0.022
    for pn, pv, interp in [
        ("mu (daily mean)",    f"{garch_params.get('mu', 0):.4f}%",   "Expected daily return"),
        ("omega",              f"{garch_params.get('omega', 0):.6f}", "Long-run variance floor"),
        ("alpha (shock)",      f"{al:.4f}",       "Shock reactivity"),
        ("beta (persistence)", f"{be:.4f}",       "Volatility persistence"),
        ("nu (tail d.f.)",     f"{nu:.2f}",       "Fat tail thickness"),
        ("alpha + beta",       f"{ps:.4f}",       "Overall persistence"),
        ("Half-life",          f"{hl:.1f} days",  "Shock decay speed"),
        ("Long-run vol",       f"{lr*100:.3f}%",  "Unconditional daily vol"),
        ("Current cond. vol",  f"{cv*100:.3f}%",  "Today's estimated vol"),
    ]:
        T(RX,      ry, pn,     GREY,  8.5, SANS)
        T(RX+0.12, ry, pv,     WHITE, 8.5, MONO)
        T(RX+0.22, ry, interp, GREY,  8,   SANS)
        ry -= 0.030

    # 6. Parameter Interpretation
    ry -= 0.024
    T(RX, ry, "PARAMETER INTERPRETATION", TEAL, 9.5, SANS, True);  ry -= 0.026
    for line in [
        f"Alpha = {al:.4f}  →  Volatility is {react} to daily return shocks on NEPSE. "
        f"A large move scales next-day variance by +{al*100:.1f}× shock².",
        f"Beta  = {be:.4f}  →  {pdesc.capitalize()}. "
        f"Shocks take ~{hl:.0f} trading days to decay to half their initial impact.",
        f"Nu    = {nu:.2f}   →  {tdesc.capitalize()}. "
        "A normal-distribution VaR would underestimate tail risk on NEPSE.",
    ]:
        T(RX, ry, line, GREY, 7.5, MONO);  ry -= 0.024

    # 7. Risk Interpretation
    ry -= 0.024
    T(RX, ry, "RISK INTERPRETATION", TEAL, 9.5, SANS, True);  ry -= 0.026
    for line in [
        f"Over any 21-day period (~1 calendar month), GARCH estimates a 1% probability of losing",
        f"more than {_npr(gv_r)} ({gv_pct:.2f}% of NAV).  "
        f"ES/CVaR (worst-1% avg loss): {_npr(es_r)} ({es_pct:.2f}% of NAV).",
        f"Volatility clustering (persistence = {ps:.4f}, half-life ~{hl:.0f}d) means NEPSE shock effects linger for days.",
        f"Fat tails (ν = {nu:.1f}): more probability in extreme moves than a normal distribution predicts.",
        f"Current vol ({cv*100:.3f}%/day) is {dir_word} long-run avg ({lr_str}) — {regime} vol regime.",
        f"GARCH VaR is {hi_lo} than naïve √21 by {diff_pct:.1f}%. More trustworthy because it conditions on",
        f"where volatility actually is today, not the unconditional average across the full historical window.",
    ]:
        T(RX, ry, line, GREY, 7, MONO);  ry -= 0.022

    # ── Disclaimer ────────────────────────────────────────────────────────────
    fig.text(0.04, 0.025,
        "This report was generated automatically by the NEPSE Portfolio VaR Model. "
        "All values in NPR. Past performance does not guarantee future results. VaR and ES are "
        "statistical estimates subject to model assumptions including: normal/Student-t return "
        "distributions, GARCH volatility dynamics, and Ledoit-Wolf covariance shrinkage. "
        "This report is for internal risk monitoring purposes only.",
        color=DREY, fontsize=7, fontfamily=SANS, va="bottom", transform=fig.transFigure)

    return fig


if __name__ == "__main__":
    result = run_garch_model(standalone=True)
    if result is not None:
        fig, summary_fig, _ = result
        plt.close(fig)
        plt.close(summary_fig)
