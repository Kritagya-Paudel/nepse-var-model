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

from datetime import date, datetime
from math import ceil, log, sqrt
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
LOOKBACK_SHORT    = 280    # daily & 21-day GARCH lookback
LOOKBACK_LONG     = 720    # 1-year VaR only — restricted matrix, disclosed in the PDF
N_SIMS            = 100_000
HORIZON           = 21
HORIZON_1Y        = 240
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

def get_latest_price(ticker: str, data_dir: Path):
    """Latest available closing price for `ticker`, or None if no price file exists."""
    fpath = data_dir / f"{ticker}.csv"
    if not fpath.exists():
        return None
    df = pd.read_csv(fpath, parse_dates=["Date"])
    df = df.sort_values("Date")
    return float(df["Close"].iloc[-1])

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
    kitta_col     = _find_col("kitta", "balance", optional=True)
    valuation_col = _find_col("valuation", "current val", optional=True)
    listed_col    = _find_col("listed", optional=True)

    rename = {ticker_col: "ticker"}
    if kitta_col:
        rename[kitta_col] = "shares"
    if valuation_col:
        rename[valuation_col] = "valuation"
    if listed_col:
        rename[listed_col] = "listed"
    df = df.rename(columns=rename)

    # Keep ALL sector/subsector columns (needed by detect_cemf_tickers)
    sector_cols = [c for c in df.columns if "sector" in c.lower()]
    keep = ["ticker"]
    if kitta_col:
        keep.append("shares")
    if valuation_col:
        keep.append("valuation")
    if listed_col:
        keep.append("listed")
    keep += sector_cols
    df = df[keep].copy()

    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df = df[
        (df["ticker"].str.len() > 0) &
        (df["ticker"] != "NAN")
    ].copy().reset_index(drop=True)

    if valuation_col is None and kitta_col is not None:
        print("  No valuation column found — computing from latest prices in nepse_data/")
        df["shares"] = df["shares"].apply(_clean_number)
        valuations = []
        for t, sh in zip(df["ticker"], df["shares"]):
            price = get_latest_price(t, DATA_DIR) or 0.0
            val   = sh * price
            valuations.append(val)
            print(f"    {t}: {sh:,.0f} shares × NPR {price:,.2f} = NPR {val/1e7:.2f} Cr")
        df["valuation"] = valuations
    else:
        df["valuation"] = df["valuation"].apply(_clean_number)

    if listed_col:
        df["listed"] = df["listed"].astype(str).str.strip().str.upper()
    else:
        df["listed"] = "YES"

    df = df[
        (df["listed"] == "YES") &
        (df["valuation"] > 0)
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
            if len(s) >= LOOKBACK_SHORT:
                price_map[t] = s
            else:
                print(f"  WARNING: {t} has only {len(s)} rows (need {LOOKBACK_SHORT}) — skipping (thin data).")
        except Exception:
            not_on_sharesansar.append(t)
            print(f"\033[91m  NOT ON SHARESANSAR: {t} — skipping. "
                  "Check the symbol manually on sharesansar.com.\033[0m")

    if not price_map:
        raise RuntimeError(
            "No non-CEMF price data loaded. "
            "Ensure nepse_data/TICKER.csv files exist with Date and Close columns."
        )

    # All stocks in price_map passed the >= LOOKBACK_SHORT threshold.
    # This safety net only triggers in the extreme edge case where the threshold
    # was met but the aligned price matrix is still shorter than requested.
    min_rows           = min(len(s) for s in price_map.values())
    effective_lookback = min(LOOKBACK_SHORT, min_rows)
    if effective_lookback < LOOKBACK_SHORT:
        print(f"  WARNING: Lookback reduced to {effective_lookback} days "
              f"(all remaining stocks have fewer than {LOOKBACK_SHORT} rows).\n")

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

# ── 4b. Load returns — restricted long-history matrix, 1-year VaR only ───────
def load_returns_long(portfolio_df: pd.DataFrame, total_val: float, data_dir=None):
    """
    Same as load_returns() but keeps only tickers with >= LOOKBACK_LONG rows of
    price history, tailed to the last LOOKBACK_LONG trading days. Used
    exclusively by the 1-year (240-day) VaR analysis, which needs a real ~3-year
    sample to fit variance-targeted GARCH and build historical 240-day windows —
    the daily/21-day model keeps using load_returns() (LOOKBACK_SHORT) unchanged.

    Tickers that fail the threshold (thin data or missing from nepse_data/) are
    silently dropped here — they were already reported once by load_returns()
    for the short-horizon matrix — but tracked and returned so the 1-year report
    can disclose exactly what fraction of portfolio value is not covered.

    Returns (returns_df, weights_array, tickers_list, portfolio_value_long,
             excluded_value_long, excluded_tickers_long) where
    excluded_tickers_long is a list of (ticker, rows_or_None) tuples —
    rows_or_None is None when the ticker has no price file at all.
    """
    _data_dir   = Path(data_dir) if data_dir is not None else DATA_DIR
    _mf_index   = _data_dir / "NEPSE_MF_INDEX.csv"
    tickers_all = portfolio_df["ticker"].tolist()

    cemf_tickers_set = detect_cemf_tickers(portfolio_df)
    cemf_in_port      = [t for t in tickers_all if t in cemf_tickers_set]
    regular           = [t for t in tickers_all if t not in cemf_tickers_set]

    mf_series = None
    if _mf_index.exists():
        try:
            _mf = pd.read_csv(_mf_index, parse_dates=["Date"], index_col="Date")
            mf_series = _mf["Close"].sort_index()
        except Exception:
            pass

    price_map = {}
    excluded_tickers_long = []
    for t in regular:
        fpath = _data_dir / f"{t}.csv"
        if not fpath.exists():
            excluded_tickers_long.append((t, None))
            continue
        try:
            _df = pd.read_csv(fpath, parse_dates=["Date"], index_col="Date")
            s   = _df["Close"].sort_index()
            if len(s) >= LOOKBACK_LONG:
                price_map[t] = s
            else:
                excluded_tickers_long.append((t, len(s)))
        except Exception:
            excluded_tickers_long.append((t, None))

    if not price_map:
        return (pd.DataFrame(), np.array([]), [], 0.0, total_val,
                excluded_tickers_long + [(t, None) for t in cemf_in_port])

    min_rows           = min(len(s) for s in price_map.values())
    effective_lookback = min(LOOKBACK_LONG, min_rows)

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
            excluded_tickers_long.extend((t, None) for t in cemf_in_port)

    available = list(ret_df.columns)
    ordered   = [t for t in tickers_all if t in available]
    ret_df    = ret_df[ordered]

    port_sub            = portfolio_df[portfolio_df["ticker"].isin(ordered)].copy()
    portfolio_value_long = port_sub["valuation"].sum()
    port_sub["weight"]   = port_sub["valuation"] / portfolio_value_long
    weights_long         = port_sub.set_index("ticker")["weight"].reindex(ordered).values

    excluded_value_long = total_val - portfolio_value_long

    return (ret_df, weights_long, ordered, portfolio_value_long,
            excluded_value_long, excluded_tickers_long)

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

# ── 5b. Variance-targeted GARCH refit — long (240-day) horizon only ──────────
def fit_garch_long_horizon(port_returns: np.ndarray):
    """
    Refit GARCH(1,1)-t for use in the 240-day simulation only. When the fitted
    process is near-integrated (alpha+beta >= 0.97), naively compounding it
    240 steps explodes into unrealistic losses — variance targeting caps
    persistence at 0.92 (preserving the alpha/beta ratio) and recomputes omega
    from the sample variance, so the long-run variance stays anchored to what
    the data actually shows instead of blowing up via omega/(1-alpha-beta).

    Returns (result_vt, alpha, beta, omega, nu, mu, was_capped) — the fitted
    result plus the (possibly capped) parameters to simulate with.
    """
    am = arch_model(
        port_returns * 100,
        vol="GARCH", p=1, q=1,
        mean="Constant", dist="t",
    )
    result_vt = am.fit(
        disp="off",
        starting_values=None,
        options={"maxiter": 2000, "ftol": 1e-9},
    )

    alpha = result_vt.params["alpha[1]"]
    beta  = result_vt.params["beta[1]"]
    persistence = alpha + beta

    if persistence >= 0.97:
        target_persistence = 0.92
        scale   = target_persistence / persistence
        alpha_c = alpha * scale
        beta_c  = beta  * scale
        sample_var = (port_returns * 100).var()
        omega_c    = sample_var * (1 - alpha_c - beta_c)

        print(f"  Near-integrated process detected (alpha+beta={persistence:.4f})")
        print("  Applying variance targeting for 240-day fit:")
        print(f"  alpha: {alpha:.4f} -> {alpha_c:.4f}")
        print(f"  beta:  {beta:.4f}  -> {beta_c:.4f}")
        print(f"  omega: {result_vt.params['omega']:.6f} -> {omega_c:.6f}")
        print(f"  Long-run vol: {(sample_var**0.5):.4f}% (sample-matched)")

        return (result_vt, alpha_c, beta_c, omega_c,
                result_vt.params["nu"], result_vt.params["mu"], True)

    return (result_vt, alpha, beta, result_vt.params["omega"],
            result_vt.params["nu"], result_vt.params["mu"], False)

# ── 6. GARCH simulation — generalized horizon ────────────────────────────────
def simulate_garch_horizon(result, portfolio_value: float, horizon: int,
                           alpha_override=None, beta_override=None,
                           omega_override=None, mu_override=None) -> np.ndarray:
    """
    Simulate N_SIMS independent `horizon`-day paths using fitted GARCH(1,1)-t
    parameters (reuses the already-fitted `result` — no refitting).
    alpha_override / beta_override / omega_override let the caller substitute
    variance-targeted parameters (used for the 240-day horizon) without
    touching nu or the starting conditional volatility, which still
    come from `result`.
    mu_override replaces the fitted constant mean (pass 0.0 for a zero-drift
    long-horizon simulation — the Student-t MLE mean tracks the median of
    skewed returns, not the mean, and compounding that bias over 240 days
    distorts the loss quantiles; over 21 days the effect is negligible).
    All arithmetic is in decimal return units.
    Returns array of portfolio PnL in NPR (shape: N_SIMS,).
    """
    mu    = mu_override if mu_override is not None else result.params["mu"]
    omega = omega_override if omega_override is not None else result.params["omega"]
    alpha = alpha_override if alpha_override is not None else result.params["alpha[1]"]
    beta  = beta_override  if beta_override  is not None else result.params["beta[1]"]
    nu    = result.params["nu"]

    # Starting variance — from last fitted conditional volatility (% → decimal)
    cond_vol_arr = np.asarray(result.conditional_volatility)
    sigma2_0     = (cond_vol_arr[-1] / 100) ** 2

    sigma2      = np.full(N_SIMS, sigma2_0)
    cum_returns = np.ones(N_SIMS)

    # arch fits a *standardized* t(nu) with E[z²]=1.
    # scipy's t.rvs(df=nu) has variance nu/(nu-2), so we rescale.
    scale = sqrt(nu / (nu - 2)) if nu > 2 else 1.0

    for _ in range(horizon):
        z            = stats.t.rvs(df=nu, size=N_SIMS) / scale
        r_t          = (mu / 100) + np.sqrt(sigma2) * z
        cum_returns *= (1 + r_t)
        # omega in %² → divide by 10 000 to convert to decimal²
        sigma2 = omega / 10_000 + alpha * (r_t - mu / 100) ** 2 + beta * sigma2

    pnl = (cum_returns - 1) * portfolio_value
    return pnl

def simulate_garch(result, portfolio_value: float) -> np.ndarray:
    """Simulate N_SIMS independent 21-day paths (default horizon, fitted params)."""
    return simulate_garch_horizon(result, portfolio_value, HORIZON)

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

# ── 7b. Historical 240-day rolling VaR ────────────────────────────────────────
def compute_hist_var_1y(port_returns: np.ndarray, portfolio_value: float):
    """
    Empirical 240-day rolling-window VaR from the available return history.
    Returns hist_var_1y (NPR, positive = loss magnitude) or None if the
    history is shorter than 240 days.
    """
    n = len(port_returns)
    if n < HORIZON_1Y:
        print("  Historical 240-day VaR: N/A")
        print(f"  Only {n} days available, need >= {HORIZON_1Y}")
        print("  Collect more history or use GARCH estimate")
        return None

    n_windows = n - HORIZON_1Y + 1
    windows = [
        np.prod(1 + port_returns[i : i + HORIZON_1Y]) - 1
        for i in range(n_windows)
    ]
    hist_var_1y = -np.percentile(windows, 1.0) * portfolio_value
    print(f"  Historical: {n_windows} rolling 240-day")
    print(f"  windows from {n} days of history")
    return hist_var_1y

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
                 comp_var_21d=None, tickers=None, today=None, csv_stem=None):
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
    _tag   = f"_{csv_stem}" if csv_stem else ""
    output_path = _SCRIPT_DIR / f"nepse_var_garch{_tag}_{_today}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"Plot saved → {output_path}")
    return fig

# ── Main entry point ──────────────────────────────────────────────────────────
def run_garch_model(daily_parametric_var=None, portfolio_csv=None,
                    data_dir=None, skip_data_pipeline=False,
                    daily_hist_var=None, daily_mc_var=None, daily_es_var=None,
                    standalone=False, max_drawdown=None, max_drawdown_pct=None):
    """
    Main entry point for GARCH VaR model.
    Can be called from nepse_var_model.py or run standalone.

    If daily_parametric_var is provided, skip the input() prompt and use that
    value directly.  If portfolio_csv is provided, skip CSV auto-detection.
    If data_dir is provided, use that instead of the default nepse_data/.
    skip_data_pipeline is accepted for API compatibility but is a no-op here
    (nepse_var_garch.py has no data-download step).
    max_drawdown / max_drawdown_pct (NPR / %) are optional references from
    the performance analysis, shown in the 1-year VaR report if available.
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
    _csv_stem = Path(portfolio_csv).stem if portfolio_csv else None
    fig = plot_results(
        result, pnl, garch_var, es_garch, naive_var, hist_var_21,
        portfolio_value, ret_df.index,
        comp_var_21d=comp_var_21d, tickers=tickers, today=today, csv_stem=_csv_stem,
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

    print("\nRunning 1-year VaR analysis (240-day)...")
    print(f"Loading restricted long-history matrix (>= {LOOKBACK_LONG} rows per ticker) …")
    (ret_df_long, weights_long, tickers_long, portfolio_value_long,
     excluded_value_long, excluded_tickers_long) = load_returns_long(
        portfolio_df, initial_total_val, data_dir=_data_dir
    )
    coverage_pct = (portfolio_value_long / initial_total_val * 100) if initial_total_val else 0
    print(f"  Coverage: {len(tickers_long)} tickers, {coverage_pct:.1f}% of portfolio value "
          f"({_npr(portfolio_value_long)})")
    if excluded_tickers_long:
        excl_names = ", ".join(t for t, _ in excluded_tickers_long)
        print(f"  Excluded (insufficient {LOOKBACK_LONG}-day history): "
              f"{len(excluded_tickers_long)} ticker(s) — {excl_names}")
        print(f"  Excluded value: {_npr(excluded_value_long)} "
              f"({100 - coverage_pct:.1f}% of portfolio)")

    if not tickers_long or portfolio_value_long <= 0:
        print("  1-year VaR analysis SKIPPED — no tickers meet the "
              f"{LOOKBACK_LONG}-day history threshold.")
        one_year = None
    else:
        port_returns_long = ret_df_long.values @ weights_long

        print("Refitting GARCH with variance targeting for long-horizon simulation …")
        result_vt, alpha_vt, beta_vt, omega_vt, nu_vt, mu_vt, was_capped = \
            fit_garch_long_horizon(port_returns_long)

        drift_240 = mu_vt / 100 * HORIZON_1Y
        print(f"  Drift: fitted mu = {mu_vt:+.4f}%/day would compound to "
              f"{drift_240*100:+.1f}% over {HORIZON_1Y} days.")
        print("  Student-t MLE drift tracks the median of skewed returns, not the")
        print("  mean — unreliable at long horizons. 240-day simulation uses zero drift.")

        pnl_1y = simulate_garch_horizon(
            result_vt, portfolio_value_long, horizon=HORIZON_1Y,
            alpha_override=alpha_vt, beta_override=beta_vt, omega_override=omega_vt,
            mu_override=0.0,
        )
        # Floor PnL at -100% of portfolio value: compounding 240 fat-tailed (Student-t)
        # daily shocks can otherwise push cum_returns negative, which then flips sign on
        # subsequent multiplications and produces economically impossible losses well
        # beyond total wipeout — this would dominate and corrupt the ES/CVaR tail average.
        pnl_1y      = np.maximum(pnl_1y, -portfolio_value_long)
        hist_var_1y = compute_hist_var_1y(port_returns_long, portfolio_value_long)
        one_year = generate_1year_report(
            result_vt, pnl_1y, hist_var_1y, port_returns_long,
            portfolio_value_long, tickers_long, weights_long,
            daily_var=daily_var_input,
            garch_var_21d=garch_var,
            max_drawdown=max_drawdown,
            max_drawdown_pct=max_drawdown_pct,
            today=today,
            portfolio_value_total=initial_total_val,
            excluded_value_long=excluded_value_long,
            excluded_tickers_long=excluded_tickers_long,
            coverage_pct=coverage_pct,
            portfolio_name=_csv_stem,
            vt_params={
                "alpha": alpha_vt, "beta": beta_vt, "omega": omega_vt,
                "nu": nu_vt, "mu": mu_vt, "mu_sim": 0.0, "was_capped": was_capped,
            },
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
        "one_year":        one_year,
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
      f"Lookback: {LOOKBACK_SHORT} trading days   |   "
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


# ── 12. 1-Year (240-Day) VaR Analysis ─────────────────────────────────────────
def _plot_1year_chart(pnl_1y, garch_var_1y, es_garch_1y, hist_var_1y, naive_var_1y,
                      daily_var, garch_var_21d, today=None, csv_stem=None,
                      was_capped=False):
    """2-panel dark-theme chart: simulated 1-year PnL distribution (top) and
    a VaR-across-horizons comparison bar chart (bottom)."""
    fig = plt.figure(figsize=(20, 12))
    fig.patch.set_facecolor("#0e1117")
    gs  = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.4, 1])
    npr_fmt = FuncFormatter(_npr_ax)

    c = {"garch": "#81c784", "es": "#f06292", "hist": "#4fc3f7", "naive": "#ffb74d"}

    # ── Panel 1: Simulated 1-year PnL distribution ──────────────────────────
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor("#1a1d27")

    p_lo  = np.percentile(pnl_1y, 0.1)
    p_hi  = np.percentile(pnl_1y, 99.9)
    pnl_v = pnl_1y[(pnl_1y >= p_lo) & (pnl_1y <= p_hi)]

    _, bins, patches = ax1.hist(pnl_v, bins=120, color=c["garch"],
                                alpha=0.65, edgecolor="none")
    for patch, left in zip(patches, bins[:-1]):
        if left <= -garch_var_1y:
            patch.set_facecolor("#ef5350")
            patch.set_alpha(0.9)

    ax1.axvline(-garch_var_1y, color=c["garch"], lw=2, ls="--",
                label=f"GARCH VaR  {_npr(garch_var_1y)}")
    ax1.axvline(-es_garch_1y, color=c["es"], lw=2, ls="-",
                label=f"ES (CVaR)  {_npr(es_garch_1y)}")
    if hist_var_1y is not None:
        ax1.axvline(-hist_var_1y, color=c["hist"], lw=1.5, ls=":",
                    label=f"Historical 240d  {_npr(hist_var_1y)}")
    ax1.axvline(-naive_var_1y, color=c["naive"], lw=1.5, ls=":",
                label=f"Naive √240 (not rec.)  {_npr(naive_var_1y)}")

    ax1.set_title("GARCH(1,1)-t Simulated 1-Year PnL Distribution\n"
                  "(100k paths, 240 trading days)",
                  color="white", fontsize=13, pad=10)
    ax1.set_xlabel("Portfolio PnL (NPR)", color="#cccccc")
    ax1.set_ylabel("Frequency", color="#cccccc")
    ax1.xaxis.set_major_formatter(npr_fmt)
    ax1.tick_params(colors="#aaaaaa")
    ax1.tick_params(axis="x", rotation=15)
    leg1 = ax1.legend(framealpha=0.2, labelcolor="white", fontsize=9)
    leg1.get_frame().set_edgecolor("#555555")

    # ── Panel 2: VaR across horizons — GARCH vs naive ───────────────────────
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor("#1a1d27")

    labels  = ["1-Day", "21-Day", "240-Day\nGARCH", "Naive\n(not rec.)"]
    values  = [daily_var, garch_var_21d, garch_var_1y, naive_var_1y]
    bcolors = ["#4fc3f7", "#66bb6a", "#1F9E7A", "#ffb74d"]
    bars    = ax2.bar(labels, values, color=bcolors, edgecolor="none", alpha=0.9)

    # De-emphasise the naive bar (dashed border, lighter fill)
    bars[-1].set_alpha(0.5)
    bars[-1].set_edgecolor("#ffb74d")
    bars[-1].set_linewidth(1.5)
    bars[-1].set_linestyle("--")

    y_nudge = max(values) * 0.02 if max(values) else 0.02
    for bar, val in zip(bars, values):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + y_nudge,
                 _npr(val), ha="center", va="bottom", color="white", fontsize=9)

    ax2.set_title("VaR Across Horizons — GARCH vs Naive Scaling",
                  color="white", fontsize=13, pad=10)
    ax2.set_ylabel("VaR (NPR)", color="#cccccc")
    ax2.yaxis.set_major_formatter(npr_fmt)
    ax2.tick_params(colors="#aaaaaa")

    # Direction depends on the portfolio's current vol regime vs its long-run
    # average AND fat-tail thickness — naive scaling doesn't always overstate risk.
    naive_note = ("Naive sqrt(240) overstates risk\nby ignoring volatility mean-reversion"
                  if naive_var_1y >= garch_var_1y else
                  "Naive sqrt(240) understates risk here\n"
                  "(fat tails + compounding dominate mean-reversion)")
    ax2.annotate(
        naive_note,
        xy=(3, bars[-1].get_height()),
        xytext=(1.9, max(values) * 1.12),
        color="#ffb74d", fontsize=9, ha="center",
        arrowprops=dict(arrowstyle="->", color="#ffb74d", lw=1.5),
    )
    ax2.set_ylim(top=max(values) * 1.3)

    _title = "NEPSE Portfolio 1-Year VaR Analysis  (240-Day, 99% Confidence)"
    if was_capped:
        _title += "  —  Variance-Targeted"
    plt.suptitle(_title, color="white", fontsize=15, fontweight="bold", y=0.98)
    plt.subplots_adjust(top=0.90, hspace=0.45, bottom=0.08)

    _today = today or date.today().strftime("%Y%m%d")
    _tag   = f"_{csv_stem}" if csv_stem else ""
    output_path = _SCRIPT_DIR / f"nepse_1year_var_chart{_tag}_{_today}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


def _build_1year_pdf(
    report_date_str, portfolio_name, portfolio_value, n_obs,
    garch_params, garch_var_1y, es_garch_1y, hist_var_1y, naive_var_1y,
    daily_var, garch_var_21d, max_drawdown, max_drawdown_pct,
    chart_path, output_path,
    vt_params=None, reliability=None,
    portfolio_value_total=None, excluded_value_long=None,
    excluded_tickers_long=None, coverage_pct=None,
):
    """Standalone 2-page PDF: 1-year VaR summary + parameter/results tables
    (page 1), chart (page 2). Mirrors the professional style used elsewhere
    in this project (Helvetica headings, Courier/monospace numbers, teal
    section headers)."""
    try:
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Table, TableStyle,
            Spacer, HRFlowable, PageBreak, Image,
        )
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib import colors
        from reportlab.lib.units import cm
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.enums import TA_LEFT
        from reportlab.pdfgen import canvas as rl_canvas
    except ImportError:
        print("  reportlab not available — 1-year VaR report skipped.")
        return

    TEAL   = colors.HexColor("#1F9E7A")
    ORANGE = colors.HexColor("#E87722")
    YELLOW = colors.HexColor("#FFF8DC")
    YBORD  = colors.HexColor("#E8D28A")
    DARK   = colors.HexColor("#1A1A1A")
    MID    = colors.HexColor("#555555")
    RULE   = colors.HexColor("#CCCCCC")
    ALT    = colors.HexColor("#F7F7F7")
    RED    = colors.HexColor("#C0392B")
    GREEN  = colors.HexColor("#1F9E7A")
    W, H   = A4

    dt       = datetime.strptime(report_date_str, "%Y%m%d")
    date_str = dt.strftime("%d %B %Y")

    def PS(name, font="Helvetica", size=9, color=DARK, bold=False,
           sba=4, sbb=0, lead=None, align=TA_LEFT):
        return ParagraphStyle(
            name,
            fontName="Helvetica-Bold" if bold else font,
            fontSize=size, textColor=color,
            spaceAfter=sba, spaceBefore=sbb,
            leading=lead or max(size + 3, 12),
            alignment=align,
        )

    sCT   = PS("CT1Y", bold=True, size=20, color=TEAL, sba=3)
    sCS   = PS("CS1Y", size=13, color=MID, sba=8)
    sH1   = PS("H11Y", bold=True, size=12, color=TEAL, sba=2, sbb=10)
    sMeta = PS("MT1Y", size=9, color=DARK, sba=4)
    sBody = PS("BD1Y", size=9, color=MID, sba=3, lead=14)
    sWarnBody = PS("WB1Y", size=8.5, color=DARK, sba=2, lead=13)

    def F(v):
        a = abs(v)
        if a >= 1e7: return f"NPR {v/1e7:.2f} Cr"
        if a >= 1e5: return f"NPR {v/1e5:.1f} L"
        return f"NPR {v:,.0f}"

    def _T(data, widths, hi_rows=(), right_cols=(), last_bold=False):
        n = len(data)
        cmds = [
            ("BACKGROUND",    (0,0),  (-1,0),  TEAL),
            ("TEXTCOLOR",     (0,0),  (-1,0),  colors.white),
            ("FONTNAME",      (0,0),  (-1,0),  "Helvetica-Bold"),
            ("FONTSIZE",      (0,0),  (-1,-1), 8.5),
            ("FONTNAME",      (0,1),  (-1,-1), "Helvetica"),
            ("GRID",          (0,0),  (-1,-1), 0.4, RULE),
            ("LEFTPADDING",   (0,0),  (-1,-1), 6),
            ("RIGHTPADDING",  (0,0),  (-1,-1), 6),
            ("TOPPADDING",    (0,0),  (-1,-1), 3),
            ("BOTTOMPADDING", (0,0),  (-1,-1), 3),
            ("VALIGN",        (0,0),  (-1,-1), "MIDDLE"),
        ]
        for c in right_cols:
            cmds.append(("ALIGN", (c, 0), (c, -1), "RIGHT"))
        for i in range(1, n):
            if i % 2 == 0:
                cmds.append(("BACKGROUND", (0,i), (-1,i), ALT))
        for r in hi_rows:
            if 1 <= r < n:
                cmds.append(("BACKGROUND", (0,r), (-1,r), colors.HexColor("#D6EDE7")))
        if last_bold and n > 1:
            cmds.extend([
                ("FONTNAME",   (0,n-1), (-1,n-1), "Helvetica-Bold"),
                ("BACKGROUND", (0,n-1), (-1,n-1), colors.HexColor("#D6EDE7")),
            ])
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle(cmds))
        return t

    class _FC(rl_canvas.Canvas):
        def __init__(self, *a, **kw):
            rl_canvas.Canvas.__init__(self, *a, **kw)
            self._sp = []
        def showPage(self):
            self._sp.append(dict(self.__dict__))
            self._startPage()
        def save(self):
            tot = len(self._sp)
            for st in self._sp:
                self.__dict__.update(st)
                self.saveState()
                self.setStrokeColor(RULE); self.setLineWidth(0.5)
                self.line(2*cm, 1.6*cm, W - 2*cm, 1.6*cm)
                self.setFont("Helvetica", 7); self.setFillColor(MID)
                self.drawString(2*cm, 1.2*cm,
                    f"NEPSE Portfolio 1-Year VaR Report — {date_str}")
                self.drawRightString(W - 2*cm, 1.2*cm,
                    f"Page {self._pageNumber} of {tot}")
                self.restoreState()
                rl_canvas.Canvas.showPage(self)
            rl_canvas.Canvas.save(self)

    doc   = SimpleDocTemplate(
        str(output_path), pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm,  bottomMargin=2.5*cm,
    )
    story = []
    sp  = lambda h=0.2: Spacer(1, h * cm)
    thr = lambda: HRFlowable(width="100%", thickness=1.2, color=TEAL, spaceAfter=4)

    def sec(title):
        story.append(Paragraph(title, sH1))
        story.append(thr())
        story.append(sp(0.1))

    al = garch_params["alpha"]; be = garch_params["beta"]; nu = garch_params["nu"]
    ps = garch_params.get("persistence", al + be)
    hl = garch_params["half_life"]
    lr = garch_params["long_run_vol"]
    cv = garch_params["current_vol"]
    hl_str = f"{hl:.1f}" if hl != float("inf") else "∞"
    lr_str = f"{lr*100:.3f}%" if lr is not None else "N/A"

    garch_pct = garch_var_1y / portfolio_value * 100 if portfolio_value else 0
    es_pct    = es_garch_1y  / portfolio_value * 100 if portfolio_value else 0
    naive_pct = naive_var_1y / portfolio_value * 100 if portfolio_value else 0
    hist_pct  = hist_var_1y / portfolio_value * 100 if (hist_var_1y is not None and portfolio_value) else None

    reliability = reliability or {}
    rel_note    = reliability.get("note", "RELIABLE")
    rel_color_name = reliability.get("color", "green")
    rel_text    = reliability.get("text", "")
    rel_badge_color = {"green": GREEN, "orange": ORANGE, "red": RED}.get(rel_color_name, GREEN)

    months_needed = ceil((HORIZON_1Y - n_obs) / 20) if n_obs < HORIZON_1Y else 0

    # ══════════════════════════════════════════════════════════════════════
    # PAGE 1 — Summary and Numbers
    # ══════════════════════════════════════════════════════════════════════
    story += [
        Paragraph("1-YEAR VALUE AT RISK ANALYSIS", sCT),
        Paragraph("99% Confidence | 240-Day Horizon | NEPSE Portfolio", sCS),
        sp(0.3),
    ]
    for line in [
        f"<b>Date:</b>  {date_str}",
        f"<b>Portfolio:</b>  {portfolio_name}",
        f"<b>Portfolio Value:</b>  {F(portfolio_value)}",
    ]:
        story.append(Paragraph(line, sMeta))
    if coverage_pct is not None:
        cov_line = f"<b>Portfolio coverage (720-day):</b>  {coverage_pct:.1f}%  ({F(portfolio_value)})"
        story.append(Paragraph(cov_line, sMeta))
        if excluded_tickers_long:
            excl_pct   = 100 - coverage_pct
            excl_names = ", ".join(t for t, _ in excluded_tickers_long)
            excl_line = (
                f"<b>Excluded (insufficient 3yr history):</b>  "
                f"{len(excluded_tickers_long)} ticker(s)  "
                f"({F(excluded_value_long)}, {excl_pct:.1f}%)  —  {excl_names}"
            )
            story.append(Paragraph(excl_line, sMeta))
    story.append(sp(0.2))

    disclaimer = (
        "<b>IMPORTANT:</b>  This analysis uses GARCH simulation and historical "
        "rolling windows to estimate 1-year portfolio risk. The naive "
        "square-root-of-time scaling approach is intentionally excluded — it "
        "assumes constant volatility for 240 days which is unrealistic for "
        f"NEPSE. GARCH volatility mean-reverts with a half-life of {hl_str} days, "
        "making simulation materially more accurate than scaling for long horizons."
        "<br/><br/>"
        "<b>GARCH RELIABILITY NOTE:</b>  When the GARCH persistence parameter "
        "(alpha + beta) exceeds 0.95, the model becomes near-integrated and "
        "240-day simulations may produce unrealistically large VaR estimates. "
        "In such cases the model automatically applies variance targeting to "
        "constrain parameters, and flags the Historical 240-day estimate as "
        "the more reliable reference. The original and adjusted parameters are "
        "both shown in the parameters table."
        "<br/><br/>"
        "<b>DRIFT NOTE:</b>  The 240-day simulation assumes zero drift. The "
        "fitted GARCH constant mean (Student-t MLE) tracks the median of the "
        "skewed daily return distribution rather than its mean, and compounding "
        "that bias over 240 days materially distorts the loss quantiles. The "
        "21-day analysis, where the drift effect is negligible, is unaffected."
        + ((
            "<br/><br/>"
            "<b>COVERAGE NOTE:</b>  This 1-year analysis requires a full ~3-year "
            "price history per ticker and runs on a RESTRICTED portfolio matrix — "
            "tickers without enough history are excluded (see above), and the "
            "VaR/ES figures below are percentages of the COVERED value only, not "
            "the full portfolio. The daily and 21-day VaR analyses elsewhere in "
            "this report cover the full portfolio and use a shorter (280-day) "
            "lookback, so the two analyses are NOT directly comparable."
        ) if excluded_tickers_long else "")
    )
    dbox = Table([[Paragraph(disclaimer, sWarnBody)]], colWidths=[17*cm])
    dbox.setStyle(TableStyle([
        ("BACKGROUND",   (0,0), (-1,-1), YELLOW),
        ("BOX",          (0,0), (-1,-1), 0.8, YBORD),
        ("LEFTPADDING",  (0,0), (-1,-1), 10),
        ("RIGHTPADDING", (0,0), (-1,-1), 10),
        ("TOPPADDING",   (0,0), (-1,-1), 8),
        ("BOTTOMPADDING",(0,0), (-1,-1), 8),
    ]))
    story += [dbox, sp(0.3)]

    # — Section 2: Model parameters —
    if vt_params:
        av = vt_params["alpha"]; bv = vt_params["beta"]; ov = vt_params["omega"]
        psv = av + bv
        lrv = sqrt(ov / (1 - psv)) / 100 if psv < 1 else None
        lrv_str = f"{lrv*100:.3f}%" if lrv is not None else "N/A"
        hlv = log(0.5) / log(psv) if 0 < psv < 1 else float("inf")
        hlv_str = f"{hlv:.1f}" if hlv != float("inf") else "∞"

        sec(f"2.  Model Parameters  (Original {LOOKBACK_LONG}-Day Fit vs. Variance-Targeted)")
        story.append(_T(
            [
                ["Parameter", "Original", "Adjusted (VT)"],
                ["alpha",             f"{al:.4f}",   f"{av:.4f}"],
                ["beta",              f"{be:.4f}",   f"{bv:.4f}"],
                ["omega",             f"{garch_params['omega']:.6f}", f"{ov:.6f}"],
                ["alpha + beta",      f"{ps:.4f}",   f"{psv:.4f}"],
                ["mu (drift, %/day)", f"{garch_params['mu']:+.4f}%", "0 (zero-drift)"],
                ["Long-run vol",      lr_str,        lrv_str],
                ["Half-life (days)",  hl_str,        hlv_str],
            ],
            [6*cm, 5.5*cm, 5.5*cm],
        ))
    else:
        sec(f"2.  Model Parameters  ({LOOKBACK_LONG}-Day Fit — Zero-Drift Simulation)")
        story.append(_T(
            [
                ["Parameter", "Value"],
                ["mu (fitted)",          f"{garch_params['mu']:.6f}%  (0 used in 240d sim)"],
                ["omega",                f"{garch_params['omega']:.6f}"],
                ["alpha (shock)",        f"{al:.4f}"],
                ["beta (persistence)",   f"{be:.4f}"],
                ["nu (tail d.f.)",       f"{nu:.4f}"],
                ["alpha + beta",         f"{ps:.6f}"],
                ["Vol half-life",        f"{hl_str} days"],
                ["Long-run daily vol",   lr_str],
                ["Current cond. vol",    f"{cv*100:.3f}%/day"],
            ],
            [7*cm, 10*cm],
        ))
    story.append(sp(0.3))

    # — Section 3: 1-Year VaR Results —
    sec("3.  1-Year VaR Results  (99% Confidence, 240-Day Horizon)")

    hist_is_primary = reliability.get("primary_method") == "Historical (240d)"

    if n_obs < HORIZON_1Y:
        hist_val_str = "N/A"
        hist_pct_str = f"insufficient history (need 240+ days, have {n_obs} days)"
        hist_note    = f"Run model again in ~{months_needed} month(s)"
    elif hist_var_1y is not None:
        hist_val_str = F(hist_var_1y)
        hist_pct_str = f"{hist_pct:.3f}%"
        hist_note    = "Primary estimate (reliability-selected)" if hist_is_primary else "Empirical lower bound"
    else:
        hist_val_str = "N/A"
        hist_pct_str = "insufficient history"
        hist_note    = "Insufficient history"

    garch_note = "De-prioritized — see reliability note below" if hist_is_primary else "Primary estimate"

    story.append(_T(
        [
            ["Method", "VaR (NPR)", "VaR (%)", "Note"],
            ["GARCH(1,1)-t",     F(garch_var_1y), f"{garch_pct:.3f}%", garch_note],
            ["Historical (240d)", hist_val_str,   hist_pct_str, hist_note],
            ["ES / CVaR",        F(es_garch_1y),  f"{es_pct:.3f}%", "Stress scenario"],
            ["Naive sqrt(240)",  F(naive_var_1y), f"{naive_pct:.3f}%",
             "NOT recommended — reference only"],
        ],
        [4*cm, 4*cm, 3*cm, 6*cm],
        hi_rows=(2,) if hist_is_primary else (1,), right_cols=(1, 2),
    ))
    story.append(sp(0.15))

    badge_text = f"{rel_note} — {rel_text}"
    badge = Table([[Paragraph(badge_text, PS('badge', size=8.5, color=colors.white, bold=True, lead=12))]],
                  colWidths=[17*cm])
    badge.setStyle(TableStyle([
        ("BACKGROUND",    (0,0), (-1,-1), rel_badge_color),
        ("LEFTPADDING",   (0,0), (-1,-1), 10),
        ("RIGHTPADDING",  (0,0), (-1,-1), 10),
        ("TOPPADDING",    (0,0), (-1,-1), 6),
        ("BOTTOMPADDING", (0,0), (-1,-1), 6),
    ]))
    story += [badge, sp(0.3)]

    # — Section 4: Context table comparing horizons —
    sec("4.  Context — VaR Across Horizons")
    ctx_rows = [
        ["Horizon", "VaR (NPR)", "VaR (%)", "Method"],
        ["1 Day",   F(daily_var),     f"{(daily_var/portfolio_value*100 if portfolio_value else 0):.3f}%",   "Parametric"],
        ["21 Days", F(garch_var_21d), f"{(garch_var_21d/portfolio_value*100 if portfolio_value else 0):.3f}%", "GARCH(1,1)-t"],
        ["240 Days", F(garch_var_1y), f"{garch_pct:.3f}%", "GARCH(1,1)-t"],
    ]
    if max_drawdown is not None and max_drawdown_pct is not None:
        ctx_rows.append([
            "Observed Max DD", F(max_drawdown), f"{max_drawdown_pct:.2f}%",
            "Historical (lookback) — not a VaR",
        ])
    story.append(_T(ctx_rows, [3.5*cm, 4*cm, 3*cm, 6.5*cm], right_cols=(1, 2)))
    story.append(sp(0.3))

    # — Section 5: Plain English interpretation —
    primary_method = reliability.get("primary_method", "GARCH(1,1)-t")
    primary_var    = reliability.get("primary_var", garch_var_1y)
    primary_pct    = primary_var / portfolio_value * 100 if (portfolio_value and primary_var is not None) else 0

    sec("5.  Plain English Interpretation")
    for para in [
        f"Over any 240-trading-day period (~1 calendar year), the <b>{primary_method}</b> "
        f"estimate — the reliability-selected primary (see badge above) — puts a "
        f"<b>1% probability</b> of the portfolio losing more than "
        f"<b>{F(primary_var)}</b> ({primary_pct:.2f}% of NAV).",

        f"GARCH gives a different number than naive square-root-of-time scaling because "
        f"NEPSE volatility <b>mean-reverts</b> — after a shock, conditional volatility "
        f"decays back toward its long-run average ({lr_str}/day) with a half-life of "
        f"~{hl_str} days. Naive scaling assumes today's volatility stays constant for the "
        f"entire year, which overstates risk once volatility is already elevated and "
        f"understates it once volatility is unusually calm. GARCH simulation instead lets "
        f"volatility evolve realistically path-by-path.",

        f"If the worst 1% of years occurs, the <b>Expected Shortfall (ES / CVaR)</b> — the "
        f"average loss in that tail — is <b>{F(es_garch_1y)}</b> ({es_pct:.2f}% of NAV).",
    ]:
        story += [Paragraph(para, sBody), sp(0.1)]
    story.append(sp(0.2))

    # — Section 6: Limitations —
    sec("6.  Limitations Specific to 1-Year VaR")
    for line in [
        "Static weights are assumed for the full 240-day horizon — the actual fund "
        "trades actively, so real portfolio composition will drift over a year.",
        "The covariance/correlation structure across holdings is assumed constant; "
        "correlations between NEPSE sectors can shift materially over a year.",
        f"GARCH parameters were fitted on {LOOKBACK_SHORT} days of data — parameter "
        "uncertainty compounds at longer horizons and is not reflected in the point estimate.",
        "The historical method has very few non-overlapping 240-day windows given "
        f"{LOOKBACK_SHORT}-day data availability, so its empirical VaR estimate is noisy.",
    ]:
        story += [Paragraph(f"•  {line}", sBody), sp(0.05)]

    # ══════════════════════════════════════════════════════════════════════
    # PAGE 2 — Charts
    # ══════════════════════════════════════════════════════════════════════
    story.append(PageBreak())
    sec("7.  Charts")
    img_w = 17 * cm
    img_h = img_w * (12 / 20)
    story.append(Image(str(chart_path), width=img_w, height=img_h))

    doc.build(story, canvasmaker=_FC)
    print(f"1-Year VaR report saved → {output_path}")


def generate_1year_report(
    result, pnl_1y, hist_var_1y, port_returns,
    portfolio_value, tickers, weights,
    daily_var, garch_var_21d,
    max_drawdown=None, max_drawdown_pct=None,
    today=None, portfolio_name=None,
    vt_params=None,
    portfolio_value_total=None, excluded_value_long=None,
    excluded_tickers_long=None, coverage_pct=None,
):
    """
    1-year (240-day) VaR analysis, run on the RESTRICTED long-history return
    matrix (>= LOOKBACK_LONG rows/ticker — see load_returns_long), not the
    280-day matrix used for daily/21-day VaR. `pnl_1y` comes from a zero-drift
    240-day simulation (fitted t-MLE mu excluded — see simulate_garch_horizon),
    with variance-targeted parameters when the long-matrix GARCH fit is
    near-integrated (see fit_garch_long_horizon); `result` here is always the
    ORIGINAL, unadjusted fit ON THE LONG MATRIX — used only to report original
    persistence/vol/half-life and to decide which estimate (GARCH vs Historical)
    is the reliable primary. `portfolio_value` is the value of the covered
    (long-history) tickers only — `portfolio_value_total`, `excluded_value_long`,
    `excluded_tickers_long`, `coverage_pct` describe what was left out, so the
    report can disclose that this analysis is NOT directly comparable to the
    daily/21-day VaR, which covers the full portfolio.
    Naive sqrt(240) scaling is computed ONLY as a labelled reference point —
    it is not used as an estimate anywhere in this analysis.

    Prints a terminal report, then builds a 2-panel chart and a standalone
    2-page PDF. Returns a dict of results and output paths.
    """
    mu    = result.params["mu"]
    omega = result.params["omega"]
    alpha = result.params["alpha[1]"]
    beta  = result.params["beta[1]"]
    nu    = result.params["nu"]
    original_persistence = alpha + beta
    long_run_vol = sqrt(omega / (1 - original_persistence)) / 100 if original_persistence < 1 else None
    current_vol  = float(np.asarray(result.conditional_volatility)[-1]) / 100
    half_life    = log(0.5) / log(original_persistence) if 0 < original_persistence < 1 else float("inf")

    vt_params  = vt_params or {}
    was_capped = vt_params.get("was_capped", False)

    garch_var_1y = float(-np.percentile(pnl_1y, 1.0))
    tail_mask    = pnl_1y <= -garch_var_1y
    es_garch_1y  = float(-pnl_1y[tail_mask].mean()) if tail_mask.any() else garch_var_1y

    # Naive sqrt(240) — reference only, NOT used as an estimate.
    daily_mu  = float(np.mean(port_returns))
    daily_vol = float(np.std(port_returns))
    z_99      = stats.norm.ppf(0.01)
    naive_var_1y = -(daily_mu * HORIZON_1Y + z_99 * daily_vol * sqrt(HORIZON_1Y)) * portfolio_value

    garch_pct = garch_var_1y / portfolio_value * 100 if portfolio_value else 0
    es_pct    = es_garch_1y  / portfolio_value * 100 if portfolio_value else 0
    hist_pct  = hist_var_1y / portfolio_value * 100 if (hist_var_1y is not None and portfolio_value) else None

    # ── Fix 3: reliability / primary-estimate selection ─────────────────────
    if original_persistence >= 0.97:
        primary_method    = "GARCH (variance-targeted)"
        primary_var       = garch_var_1y
        reliability_note  = "CAUTION"
        reliability_color = "orange"
        note_text = (
            f"Original GARCH persistence = {original_persistence:.4f} (near-integrated). "
            "Parameters were variance-targeted before 240-day simulation to prevent "
            "compounding distortion. Historical estimate is the most conservative reference."
        )
    elif original_persistence >= 0.95:
        primary_method    = "Historical (240d)"
        primary_var       = hist_var_1y if hist_var_1y is not None else garch_var_1y
        reliability_note  = "WARNING"
        reliability_color = "orange"
        note_text = (
            f"GARCH persistence = {original_persistence:.4f}. Near-integrated process makes "
            "GARCH unreliable for 240-day horizon. Historical simulation is preferred."
        )
    else:
        primary_method    = "GARCH(1,1)-t"
        primary_var       = garch_var_1y
        reliability_note  = "RELIABLE"
        reliability_color = "green"
        note_text = (
            f"GARCH persistence = {original_persistence:.4f}. Volatility mean-reverts with "
            f"half-life {half_life:.1f} days. 240-day simulation is reliable."
        )

    W   = 68
    sep = "─" * W
    dbl = "═" * W

    # ── Fix 4: sanity checks on the GARCH 1-year estimate ───────────────────
    print()
    garch_frac = garch_var_1y / portfolio_value if portfolio_value else 0
    if garch_frac > 0.60:
        print(f"  WARNING: 1-year GARCH VaR = {garch_frac*100:.1f}%")
        print("  This exceeds 60% of portfolio value.")
        print("  Even with variance targeting, result may be")
        print("  unreliable. Historical VaR is more trustworthy.")
        print("  Consider interpreting Historical 240d VaR instead.")

    if hist_var_1y is not None and hist_var_1y != 0:
        ratio = garch_var_1y / hist_var_1y
        if ratio > 5:
            print(f"  WARNING: GARCH/Historical ratio = {ratio:.1f}x")
            print("  Large divergence confirms near-integrated")
            print("  process issue. Historical estimate preferred.")

    if max_drawdown is not None and max_drawdown != 0:
        dd_ratio = garch_var_1y / abs(max_drawdown)
        if dd_ratio > 3:
            print(f"  WARNING: GARCH 1-year VaR is {dd_ratio:.1f}x the observed max drawdown")
            print(f"  ({_npr(garch_var_1y)} vs {_npr(abs(max_drawdown))}).")
            print("  Even after variance targeting, GARCH may still be")
            print("  overstating tail risk relative to what has actually")
            print("  been observed historically. Weigh Historical VaR accordingly.")

    excluded_tickers_long = excluded_tickers_long or []
    excl_pct = (100 - coverage_pct) if coverage_pct is not None else None

    print(f"\n{dbl}")
    print("  1-YEAR VaR ANALYSIS  (99% Confidence, 240-Day)")
    print(f"{dbl}")
    print(f"  Portfolio Value    : {_npr(portfolio_value)}"
          + (f"  (of {_npr(portfolio_value_total)} total)" if portfolio_value_total else ""))
    if coverage_pct is not None:
        print(f"  Portfolio Coverage : {coverage_pct:.1f}%  (720-day history required)")
        if excluded_tickers_long:
            excl_names = ", ".join(t for t, _ in excluded_tickers_long)
            print(f"  Excluded           : {len(excluded_tickers_long)} ticker(s), "
                  f"{_npr(excluded_value_long)} ({excl_pct:.1f}%) — {excl_names}")
            print("  NOTE: This 1-year analysis is NOT directly comparable to the")
            print("  daily/21-day VaR above, which covers the full portfolio.")
    if was_capped:
        print("  GARCH Parameters   : variance-targeted (persistence capped) for 240-day fit")
    else:
        print("  GARCH Parameters   : same fitted variance dynamics (not refitted)")
    mu_fit = vt_params.get("mu", mu)
    print(f"  Drift Assumption   : zero drift (fitted mu = {mu_fit:+.4f}%/day excluded —")
    print("                       t-MLE drift bias compounds over 240 days)")
    print(f"  Simulation Paths   : {N_SIMS:,}")
    print(f"  Horizon            : {HORIZON_1Y} trading days (~1 calendar year)")
    print(sep)
    print(f"  {'Method':<20}  {'VaR (NPR)':>14}  {'VaR (%)':>9}")
    print(sep)
    print(f"  {'GARCH(1,1)-t 240d':<20}  {_npr(garch_var_1y):>14}  {garch_pct:>8.3f}%")
    if hist_var_1y is not None:
        print(f"  {'Historical (240d)':<20}  {_npr(hist_var_1y):>14}  {hist_pct:>8.3f}%")
    else:
        print(f"  {'Historical (240d)':<20}  {'N/A':>14}  (insufficient history)")
    print(f"  {'ES / CVaR (GARCH)':<20}  {_npr(es_garch_1y):>14}  {es_pct:>8.3f}%")
    print(sep)
    print(f"  Reference: 21-Day GARCH VaR  {_npr(garch_var_21d)}")
    if max_drawdown is not None and max_drawdown_pct is not None:
        print(f"  Reference: Max Drawdown      {max_drawdown_pct:>+.2f}%  {_npr(max_drawdown)}")
    print(sep)
    print(f"  RELIABILITY: {reliability_note}  →  primary estimate = {primary_method}")
    print(f"  {note_text}")
    print(f"{dbl}\n")

    hl_str = f"{half_life:.1f}" if half_life != float("inf") else "∞"
    primary_pct = primary_var / portfolio_value * 100 if (portfolio_value and primary_var is not None) else 0

    print("  INTERPRETATION:")
    print("  Over any 240-trading-day period (~1 calendar year), the")
    print(f"  {primary_method} estimate — the reliability-selected primary —")
    print(f"  puts a 1% probability of the portfolio losing more than")
    print(f"  {_npr(primary_var)} ({primary_pct:.2f}% of NAV).\n")

    print("  NOTE: The naive sqrt(240) scaling approach is NOT")
    print("  used here. It assumes constant volatility for a full")
    print("  year which is unrealistic — GARCH volatility")
    print(f"  mean-reverts with a half-life of {hl_str} days, making")
    print("  the simulated 1-year VaR significantly different")
    print("  from simple scaling.")
    if was_capped:
        print(f"  Additionally, original persistence ({original_persistence:.4f}) was")
        print("  near-integrated, so parameters were variance-targeted")
        print("  before the 240-day simulation (see RELIABILITY above).")
    print()

    print("  GARCH vs naive sqrt(240):")
    print(f"  Naive would give: {_npr(naive_var_1y)}  —  naive (not recommended)\n")

    print("Generating 1-year VaR chart …")
    chart_path = _plot_1year_chart(
        pnl_1y, garch_var_1y, es_garch_1y, hist_var_1y, naive_var_1y,
        daily_var, garch_var_21d, today=today, csv_stem=portfolio_name,
        was_capped=was_capped,
    )
    print(f"1-Year VaR chart saved → {chart_path}")

    _today = today or date.today().strftime("%Y%m%d")
    _tag   = f"_{portfolio_name}" if portfolio_name else ""
    pdf_path = _SCRIPT_DIR / f"nepse_1year_var{_tag}_{_today}.pdf"

    _build_1year_pdf(
        report_date_str=_today,
        portfolio_name=portfolio_name or "Portfolio",
        portfolio_value=portfolio_value,
        n_obs=len(port_returns),
        garch_params={
            "mu": mu, "omega": omega, "alpha": alpha, "beta": beta, "nu": nu,
            "long_run_vol": long_run_vol, "current_vol": current_vol,
            "half_life": half_life, "persistence": original_persistence,
        },
        vt_params=vt_params if was_capped else None,
        reliability={
            "note": reliability_note, "color": reliability_color,
            "primary_method": primary_method, "primary_var": primary_var,
            "text": note_text,
        },
        garch_var_1y=garch_var_1y, es_garch_1y=es_garch_1y,
        hist_var_1y=hist_var_1y, naive_var_1y=naive_var_1y,
        daily_var=daily_var, garch_var_21d=garch_var_21d,
        max_drawdown=max_drawdown, max_drawdown_pct=max_drawdown_pct,
        chart_path=chart_path, output_path=pdf_path,
        portfolio_value_total=portfolio_value_total,
        excluded_value_long=excluded_value_long,
        excluded_tickers_long=excluded_tickers_long,
        coverage_pct=coverage_pct,
    )

    return {
        "garch_var_1y":     garch_var_1y,
        "es_garch_1y":      es_garch_1y,
        "hist_var_1y":      hist_var_1y,
        "naive_var_1y":     naive_var_1y,
        "original_persistence": original_persistence,
        "was_capped":       was_capped,
        "primary_method":   primary_method,
        "primary_var":      primary_var,
        "reliability_note": reliability_note,
        "pdf_path":         pdf_path,
        "png_path":         chart_path,
    }


if __name__ == "__main__":
    result = run_garch_model(standalone=True)
    if result is not None:
        fig, summary_fig, _ = result
        plt.close(fig)
        plt.close(summary_fig)
