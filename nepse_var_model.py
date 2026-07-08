"""
NEPSE Multi-Asset Portfolio VaR Calculator
Methods: Parametric, Historical, Monte Carlo
Data: Local CSV files from nepse_data/
Currency: NPR
"""

import warnings
warnings.filterwarnings("ignore")

import re
import shutil
import subprocess
import sys
from datetime import date, datetime
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter
import seaborn as sns
from scipy import stats
from sklearn.covariance import LedoitWolf

# ── Install reportlab (needed for terminal report PDF) ────────────────────────
try:
    import reportlab  # noqa: F401
except ImportError:
    print("Installing reportlab …")
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "reportlab", "--break-system-packages"],
        check=True,
    )

# ── TeeLogger — captures stdout to buffer while still printing to terminal ────
class TeeLogger:
    _ansi = re.compile(r'\033\[[0-9;]*m')
    def __init__(self):
        self.lines   = []
        self._stdout = sys.stdout
    def write(self, msg):
        self._stdout.write(msg)
        clean = self._ansi.sub("", msg)
        if clean.strip():
            self.lines.append(clean)
    def flush(self):
        self._stdout.flush()

# ── Config ────────────────────────────────────────────────────────────────────
CONFIDENCE        = 0.99
LOOKBACK_SHORT    = 280          # daily & 21-day GARCH lookback (1-year VaR uses its own LOOKBACK_LONG in nepse_var_garch.py)
MC_SIMS           = 100_000
HORIZON_DAYS      = 1            # change to any number of days; all calcs scale automatically
TRADING_DAYS_YEAR = 240          # NEPSE convention (used for annualised vol display)
np.random.seed(42)

_CEMF_FALLBACK = {"KEF", "C30MF", "MNMF1", "NICGF2", "CSY", "NICFC", "NIBLGF", "NIBSF2"}

_SCRIPT_DIR   = Path(__file__).resolve().parent
DATA_DIR      = _SCRIPT_DIR / "nepse_data"
MF_INDEX_FILE = DATA_DIR / "NEPSE_MF_INDEX.csv"

# ── 1. Locate Portfolio CSV ───────────────────────────────────────────────────
def find_portfolio_csv(search_dir: Path) -> Path:
    candidates = sorted(
        f for f in search_dir.glob("*.csv")
        if f.name.upper() != "NEPSE_MF_INDEX.CSV"
    )
    if not candidates:
        raise FileNotFoundError(
            f"No portfolio CSV found in {search_dir}.\n"
            "Place your holdings CSV (e.g. PL_5_Jun.csv) in the same folder as this script."
        )
    if len(candidates) == 1:
        print(f"Portfolio file detected: {candidates[0].name}\n")
        return candidates[0]
    print("Multiple CSV files found in the working directory:")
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

# ── 2. Parse Portfolio CSV ────────────────────────────────────────────────────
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

def load_portfolio(csv_path: Path):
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
    kitta_col     = _find_col("kitta", "balance")
    valuation_col = _find_col("valuation", "current val", optional=True)
    listed_col    = _find_col("listed", optional=True)

    rename = {ticker_col: "ticker", kitta_col: "shares"}
    if valuation_col:
        rename[valuation_col] = "valuation"
    if listed_col:
        rename[listed_col] = "listed"
    df = df.rename(columns=rename)

    # Keep ALL sector/subsector columns (needed by detect_cemf_tickers)
    sector_cols = [c for c in df.columns if "sector" in c.lower()]
    keep = ["ticker", "shares"]
    if valuation_col:
        keep.append("valuation")
    if listed_col:
        keep.append("listed")
    keep += sector_cols
    df = df[keep].copy()

    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df["shares"] = df["shares"].apply(_clean_number)
    df = df[
        (df["ticker"].str.len() > 0) &
        (df["ticker"] != "NAN")
    ].copy().reset_index(drop=True)

    valuation_from_prices = valuation_col is None
    if valuation_from_prices:
        print("  No valuation column found — computing from latest prices in nepse_data/")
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
    print(f"  Total portfolio value: NPR {total_val:,.2f}\n")
    return df, total_val, valuation_from_prices

# ── 3. Load Price Data & Build Returns ────────────────────────────────────────
def load_returns(tickers: list, data_dir: Path, lookback_days: int,
                 cemf_tickers: set = None) -> tuple:
    _cemf = cemf_tickers if cemf_tickers is not None else set()

    mf_series = None
    if MF_INDEX_FILE.exists():
        try:
            _mf = pd.read_csv(MF_INDEX_FILE, parse_dates=["Date"], index_col="Date")
            mf_series = _mf["Close"].sort_index()
        except Exception:
            print("  WARNING: Could not parse NEPSE_MF_INDEX.csv")
    else:
        print("  WARNING: NEPSE_MF_INDEX.csv not found — CEMF returns will be zero.")

    price_map          = {}
    not_on_sharesansar = []
    thin_data_warnings = []
    for t in tickers:
        if t in _cemf:
            continue
        fpath = data_dir / f"{t}.csv"
        if not fpath.exists():
            not_on_sharesansar.append(t)
            print(f"\033[91m  NOT ON SHARESANSAR: {t} — skipping. "
                  "Check the symbol manually on sharesansar.com.\033[0m")
            continue
        try:
            _df = pd.read_csv(fpath, parse_dates=["Date"], index_col="Date")
            s   = _df["Close"].sort_index()
            if len(s) >= lookback_days:
                price_map[t] = s
            else:
                thin_data_warnings.append((t, len(s)))
                print(f"  WARNING: {t} has only {len(s)} rows (need {lookback_days}) — skipping (thin data).")
        except Exception:
            not_on_sharesansar.append(t)
            print(f"\033[91m  NOT ON SHARESANSAR: {t} — skipping. "
                  "Check the symbol manually on sharesansar.com.\033[0m")

    if not price_map:
        raise RuntimeError(
            "No non-CEMF price data loaded. "
            "Ensure nepse_data/TICKER.csv files exist with Date and Close columns."
        )

    # All stocks in price_map passed the >= lookback_days threshold.
    # This safety net only triggers in the extreme edge case where the threshold
    # was met but the aligned price matrix is still shorter than requested.
    min_rows           = min(len(s) for s in price_map.values())
    effective_lookback = min(lookback_days, min_rows)
    if effective_lookback < lookback_days:
        print(f"  WARNING: Lookback reduced to {effective_lookback} days "
              f"(all remaining stocks have fewer than {lookback_days} rows).\n")

    price_df   = pd.concat(price_map, axis=1).sort_index()
    price_df   = price_df.ffill()
    min_stocks = int(len(price_map) * 0.80)
    price_df   = price_df.dropna(thresh=min_stocks)
    ret_df     = price_df.pct_change()
    ret_df     = ret_df.iloc[1:].fillna(0)
    ret_df     = ret_df.tail(effective_lookback)

    cemf_in_port = [t for t in tickers if t in _cemf]
    if cemf_in_port:
        if mf_series is not None:
            mf_ret = mf_series.pct_change().reindex(ret_df.index).ffill().fillna(0)
            for cemf in cemf_in_port:
                noise = np.random.normal(0, 1e-5, len(ret_df))
                ret_df[cemf] = mf_ret.values + noise
        else:
            for cemf in cemf_in_port:
                ret_df[cemf] = 0.0

    available = [t for t in tickers if t in ret_df.columns]
    ret_df    = ret_df[available]

    print(f"  {len(ret_df)} trading days loaded  "
          f"({ret_df.index[0].date()} → {ret_df.index[-1].date()})")
    print(f"  {len(ret_df.columns)} tickers in return matrix\n")
    return ret_df, not_on_sharesansar, thin_data_warnings

# ── 4. Zero-Return Frequency Table ───────────────────────────────────────────
def print_zero_return_table(returns: pd.DataFrame):
    n        = len(returns)
    zero_pct = (returns == 0).sum() / n * 100
    zero_pct = zero_pct.sort_values(ascending=False)
    sep      = "─" * 56
    print(sep)
    print("  ZERO-RETURN FREQUENCY TABLE  (illiquidity flag > 15%)")
    print(sep)
    print(f"  {'Ticker':<10}  {'Zero Days':>9}  {'% Days':>7}  {'':>10}")
    print(sep)
    for ticker, pct in zero_pct.items():
        flag      = "⚠ ILLIQUID" if pct > 15 else ""
        zero_days = int(round(pct / 100 * n))
        print(f"  {ticker:<10}  {zero_days:>9,}  {pct:>7.1f}%  {flag:>10}")
    print()

# ── 5. Ledoit-Wolf Covariance Shrinkage ──────────────────────────────────────
def shrink_covariance(returns: pd.DataFrame):
    lw = LedoitWolf()
    lw.fit(returns.values)
    print(f"  Ledoit-Wolf shrinkage coefficient: {lw.shrinkage_:.4f}\n")
    return lw.covariance_, lw.shrinkage_

# ── 6. Parametric VaR (variance-covariance) ──────────────────────────────────
def parametric_var(returns, weights, cov_mat, portfolio_val, confidence, horizon):
    mu_vec   = returns.mean().values
    port_mu  = float(weights @ mu_vec)
    port_vol = float(np.sqrt(weights @ cov_mat @ weights))
    z        = stats.norm.ppf(1 - confidence)
    var_hd   = -(port_mu * horizon + z * port_vol * np.sqrt(horizon))
    return var_hd * portfolio_val, port_mu, port_vol

# ── 7. Historical VaR ─────────────────────────────────────────────────────────
def historical_var(returns, weights, portfolio_val, confidence, horizon):
    port_rets = returns.values @ weights
    if horizon > 1:
        rolls   = np.array([
            np.prod(1 + port_rets[i:i + horizon]) - 1
            for i in range(len(port_rets) - horizon + 1)
        ])
        var_pct = -np.percentile(rolls, (1 - confidence) * 100)
    else:
        var_pct = -np.percentile(port_rets, (1 - confidence) * 100)
    return var_pct * portfolio_val, port_rets

# ── 8. Monte Carlo VaR ───────────────────────────────────────────────────────
def monte_carlo_var(returns, weights, cov_mat, portfolio_val, confidence, n_sims, horizon):
    mu_vec = returns.mean().values
    L      = np.linalg.cholesky(cov_mat)
    z      = np.random.standard_normal((n_sims, len(weights)))
    shocks = z @ L.T
    if horizon > 1:
        sim_rets = mu_vec * horizon + shocks * np.sqrt(horizon)
    else:
        sim_rets = mu_vec + shocks
    port_sim = sim_rets @ weights
    var_pct  = -np.percentile(port_sim, (1 - confidence) * 100)
    tail     = port_sim[port_sim <= -var_pct]
    es_pct   = -tail.mean() if len(tail) > 0 else var_pct
    return var_pct * portfolio_val, es_pct * portfolio_val, port_sim

# ── 9. Component VaR ──────────────────────────────────────────────────────────
def component_var(weights, cov_mat, portfolio_val, confidence):
    port_vol  = float(np.sqrt(weights @ cov_mat @ weights))
    z         = stats.norm.ppf(1 - confidence)
    marginal  = z * (cov_mat @ weights) / port_vol
    component = weights * marginal * portfolio_val
    total     = component.sum()
    pct_share = component / total * 100 if total != 0 else np.zeros_like(component)
    return component, pct_share

# ── 10. Print Summary ─────────────────────────────────────────────────────────
def print_summary(var_results, comp_var_dollar, comp_pct, tickers, weights,
                  port_mu, port_vol, portfolio_val, confidence, horizon):
    W    = 66
    sep  = "─" * W
    hlbl = f"{horizon}-Day" if horizon > 1 else "1-Day"
    ann_vol = port_vol * np.sqrt(TRADING_DAYS_YEAR) * 100
    print(f"\n{'═'*W}")
    print(f"  NEPSE PORTFOLIO VaR REPORT  |  {confidence*100:.0f}% Confidence, {hlbl}")
    print(f"{'═'*W}")
    print(f"  Portfolio Value   : NPR {portfolio_val:>22,.2f}")
    print(f"  Daily Mean        : {port_mu*100:>+10.4f}%  (NPR {port_mu*portfolio_val:>+,.0f})")
    print(f"  Daily Volatility  : {port_vol*100:>10.4f}%  (NPR {port_vol*portfolio_val:>,.0f})")
    print(f"  Annual Volatility : {ann_vol:>10.2f}%  ({TRADING_DAYS_YEAR}d/yr convention)")
    print(sep)
    print(f"  {'Method':<22}  {'VaR (NPR)':>20}  {'VaR (%)':>8}")
    print(sep)
    for method in ["parametric", "historical", "monte_carlo"]:
        val = var_results[method]
        print(f"  {method.capitalize():<22}  NPR {val:>17,.0f}  {val/portfolio_val*100:>7.3f}%")
    print(sep)
    es = var_results["expected_shortfall"]
    print(f"  {'Expected Shortfall':<22}  NPR {es:>17,.0f}  {es/portfolio_val*100:>7.3f}%")
    print(f"\n{'═'*W}")
    print(f"  COMPONENT VaR BREAKDOWN  (Parametric, {hlbl})")
    print(f"{'═'*W}")
    print(f"  {'Ticker':<10}  {'Weight':>7}  {'Comp VaR (NPR)':>20}  {'Risk Share':>10}")
    print(sep)
    for i, ticker in enumerate(tickers):
        print(f"  {ticker:<10}  {weights[i]*100:>6.2f}%  "
              f"NPR {comp_var_dollar[i]:>17,.0f}  {comp_pct[i]:>9.2f}%")
    print(sep)
    print(f"  {'TOTAL':<10}  {sum(weights)*100:>6.2f}%  "
          f"NPR {sum(comp_var_dollar):>17,.0f}  {'100.00':>9}%")
    print(f"{'═'*W}\n")

# ── 10b. Historical Performance Analysis ──────────────────────────────────────
def compute_performance(port_returns: pd.Series, portfolio_val: float,
                        parametric_var_val: float) -> dict:
    """Hypothetical performance of the current (fixed-weight) portfolio held
    static over the port_returns lookback window."""
    n = len(port_returns)
    total_return  = (1 + port_returns).prod() - 1
    annual_return = (1 + total_return) ** (TRADING_DAYS_YEAR / n) - 1
    annual_vol    = port_returns.std() * np.sqrt(TRADING_DAYS_YEAR)
    sharpe        = annual_return / annual_vol if annual_vol != 0 else 0.0

    cumulative    = (1 + port_returns).cumprod()
    rolling_max   = cumulative.cummax()
    drawdown      = (cumulative - rolling_max) / rolling_max
    max_drawdown  = drawdown.min()
    max_dd_date   = drawdown.idxmin()

    var_threshold = -parametric_var_val / portfolio_val
    var_breaches  = int((port_returns < var_threshold).sum())

    return {
        "total_return":        total_return,
        "annual_return":       annual_return,
        "annual_vol":          annual_vol,
        "sharpe":              sharpe,
        "max_drawdown":        max_drawdown,
        "max_drawdown_date":   max_dd_date,
        "worst_day_return":    port_returns.min(),
        "worst_day_date":      port_returns.idxmin(),
        "best_day_return":     port_returns.max(),
        "best_day_date":       port_returns.idxmax(),
        "positive_days":       int((port_returns > 0).sum()),
        "negative_days":       int((port_returns < 0).sum()),
        "zero_days":           int((port_returns == 0).sum()),
        "positive_pct":        (port_returns > 0).mean() * 100,
        "var_breaches":        var_breaches,
        "start_date":          port_returns.index[0],
        "end_date":            port_returns.index[-1],
        "n_days":              n,
        "cumulative":          cumulative,
        "drawdown":            drawdown,
    }

def print_performance_report(performance: dict, portfolio_val: float):
    W   = 66
    sep = "─" * W
    p   = performance
    n   = p["n_days"]

    print(f"\n{'═'*W}")
    print("  HYPOTHETICAL PERFORMANCE ANALYSIS")
    print("  (Static portfolio — current weights, 280-day lookback)")
    print(f"{'═'*W}")
    print(f"  Period          : {p['start_date'].date()} to {p['end_date'].date()} "
          f"({n} days)")
    print(f"  Portfolio Value : NPR {portfolio_val/1e7:.2f} Cr")
    print(sep)
    print("  RETURN METRICS")
    print(sep)
    print(f"  Annualized Return     : {p['annual_return']*100:>+7.2f}%")
    print(f"  Annualized Volatility : {p['annual_vol']*100:>7.2f}%")
    print(f"  Sharpe Ratio          : {p['sharpe']:>7.2f}  (0% risk-free rate)")
    print(sep)
    print("  RISK METRICS")
    print(sep)
    print(f"  Max Drawdown          : {p['max_drawdown']*100:>7.2f}%  "
          f"(NPR {p['max_drawdown']*portfolio_val/1e7:.2f} Cr)")
    print(f"  Max Drawdown Date     : {p['max_drawdown_date'].date()}")
    print(f"  Worst Single Day      : {p['worst_day_return']*100:>7.2f}%  "
          f"(NPR {p['worst_day_return']*portfolio_val/1e7:.2f} Cr)  "
          f"[{p['worst_day_date'].date()}]")
    print(f"  Best Single Day       : {p['best_day_return']*100:>+7.2f}%  "
          f"(NPR {p['best_day_return']*portfolio_val/1e7:>+.2f} Cr)  "
          f"[{p['best_day_date'].date()}]")
    breach_pct = p["var_breaches"] / n * 100
    print(f"  VaR Breaches (99%)    : {p['var_breaches']:>3} days out of {n} "
          f"({breach_pct:.1f}% — expected ~1%)")
    print(sep)
    print("  DAY DISTRIBUTION")
    print(sep)
    print(f"  Positive days : {p['positive_days']:>3}  ({p['positive_pct']:>5.1f}%)")
    neg_pct = p["negative_days"] / n * 100
    zero_pct = p["zero_days"] / n * 100
    print(f"  Negative days : {p['negative_days']:>3}  ({neg_pct:>5.1f}%)")
    print(f"  Zero days     : {p['zero_days']:>3}  ({zero_pct:>5.1f}%)")
    print(f"{'═'*W}\n")

# ── 11. Plot ──────────────────────────────────────────────────────────────────
def plot_results(hist_port_returns, mc_port_returns, var_results,
                 tickers, comp_var_dollar, comp_pct, portfolio_val, confidence, horizon,
                 csv_stem=None):

    sns.set_theme(style="darkgrid", palette="muted")
    fig = plt.figure(figsize=(20, 12))
    fig.patch.set_facecolor("#0e1117")
    gs   = gridspec.GridSpec(2, 3, figure=fig)
    hlbl = f"{horizon}-Day" if horizon > 1 else "1-Day"

    def _npr(x, _=None):
        a = abs(x)
        if a >= 1e7: return f"Rs {x/1e7:.2f}Cr"
        if a >= 1e5: return f"Rs {x/1e5:.1f}L"
        return f"Rs {x:,.0f}"

    npr_fmt = FuncFormatter(_npr)

    colors = {
        "hist":  "#4fc3f7",
        "mc":    "#81c784",
        "param": "#ffb74d",
        "es":    "#f06292",
    }
    palette = sns.color_palette("muted", max(len(tickers), 14))

    var_hist  = var_results["historical"]
    var_param = var_results["parametric"]
    var_mc    = var_results["monte_carlo"]
    es_val    = var_results["expected_shortfall"]

    # ── Panel A: Historical P&L loss distribution ──────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.set_facecolor("#1a1d27")
    hist_losses = -hist_port_returns * portfolio_val
    n_bins = min(60, max(20, len(hist_losses) // 5))
    _, bins, patches = ax1.hist(hist_losses, bins=n_bins, color=colors["hist"],
                                alpha=0.75, edgecolor="none", density=False,
                                label="Historical daily P&L")
    for patch, left in zip(patches, bins[:-1]):
        if left >= var_hist * 0.92:
            patch.set_facecolor("#ef5350")
            patch.set_alpha(0.9)
    ax1.axvline(var_hist,  color=colors["hist"],  lw=2, ls="--",
                label=f"Historical VaR  {_npr(var_hist)}")
    ax1.axvline(var_param, color=colors["param"], lw=2, ls="-.",
                label=f"Parametric VaR  {_npr(var_param)}")
    ax1.axvline(var_mc,    color=colors["mc"],    lw=2, ls=":",
                label=f"Monte Carlo VaR {_npr(var_mc)}")
    ax1.set_title(f"Historical Daily P&L Loss Distribution  ({hlbl}, {confidence*100:.0f}% VaR)",
                  color="white", fontsize=13, pad=10)
    ax1.set_xlabel(f"{hlbl} Loss (NPR)", color="#cccccc")
    ax1.set_ylabel("Frequency", color="#cccccc")
    ax1.xaxis.set_major_formatter(npr_fmt)
    ax1.tick_params(colors="#aaaaaa")
    ax1.tick_params(axis="x", rotation=15)
    leg = ax1.legend(loc="upper left", framealpha=0.2, labelcolor="white", fontsize=9)
    leg.get_frame().set_edgecolor("#555555")

    # ── Panel B: Monte Carlo loss distribution ─────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor("#1a1d27")
    mc_losses = -mc_port_returns * portfolio_val
    ax2.hist(mc_losses, bins=80, color=colors["mc"], alpha=0.7,
             edgecolor="none", density=True)
    ax2.axvline(var_mc, color=colors["mc"], lw=2, ls="--",
                label=f"MC VaR  {_npr(var_mc)}")
    ax2.axvline(es_val, color=colors["es"], lw=2, ls="-",
                label=f"ES (CVaR)  {_npr(es_val)}")
    mu_mc  = mc_losses.mean()
    sig_mc = mc_losses.std()
    xr     = np.linspace(mc_losses.min(), mc_losses.max(), 300)
    ax2.plot(xr, stats.norm.pdf(xr, mu_mc, sig_mc),
             color=colors["param"], lw=1.5, alpha=0.8, label="Normal fit")
    ax2.set_title(f"Monte Carlo Loss Distribution\n({MC_SIMS//1000}k simulations)",
                  color="white", fontsize=12)
    ax2.set_xlabel(f"Simulated {hlbl} Loss (NPR)", color="#cccccc")
    ax2.set_ylabel("Density", color="#cccccc")
    ax2.xaxis.set_major_formatter(npr_fmt)
    ax2.tick_params(colors="#aaaaaa")
    ax2.tick_params(axis="x", rotation=15)
    leg2 = ax2.legend(framealpha=0.2, labelcolor="white", fontsize=8)
    leg2.get_frame().set_edgecolor("#555555")

    # ── Panel C: VaR method comparison bar ────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor("#1a1d27")
    methods    = ["Parametric", "Historical", "Monte Carlo", "ES (CVaR)"]
    values     = [var_param, var_hist, var_mc, es_val]
    bar_colors = [colors["param"], colors["hist"], colors["mc"], colors["es"]]
    bars = ax3.bar(methods, values, color=bar_colors, edgecolor="none", alpha=0.85)
    y_nudge = max(values) * 0.012
    for bar, val in zip(bars, values):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + y_nudge,
                 _npr(val), ha="center", va="bottom", color="white", fontsize=8)
    ax3.set_title(f"VaR Method Comparison\n({confidence*100:.0f}% confidence, {hlbl})",
                  color="white", fontsize=12)
    ax3.set_ylabel("VaR (NPR)", color="#cccccc")
    ax3.yaxis.set_major_formatter(npr_fmt)
    ax3.tick_params(colors="#aaaaaa")

    # ── Panel D: Component VaR — horizontal bar (top 20 by |VaR|) ─────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor("#1a1d27")
    abs_comp = np.abs(comp_var_dollar)
    sort_idx = np.argsort(abs_comp)[::-1]
    top_n    = min(20, len(tickers))
    idx_plot = sort_idx[:top_n]
    t_labels = [tickers[i] for i in idx_plot]
    v_plot   = [abs_comp[i]   for i in idx_plot]
    c_plot   = [palette[k % len(palette)] for k in range(top_n)]
    y_pos    = np.arange(len(t_labels))
    ax4.barh(y_pos, v_plot, color=c_plot, edgecolor="none", alpha=0.85)
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(t_labels, color="#cccccc", fontsize=8)
    ax4.xaxis.set_major_formatter(npr_fmt)
    ax4.tick_params(colors="#aaaaaa", axis="x", labelsize=7)
    ax4.tick_params(axis="x", rotation=15)
    ax4.set_title(
        f"Component VaR by Asset (NPR)\n(Top {top_n} by |VaR|, Parametric {confidence*100:.0f}%)",
        color="white", fontsize=11)
    ax4.set_xlabel("Component VaR (NPR)", color="#cccccc", fontsize=9)
    ax4.invert_yaxis()

    # ── Panel E: Component VaR share — donut (top 12 + Others) ───────────
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.set_facecolor("#1a1d27")
    N_DONUT  = 12
    top_idx  = np.argsort(abs_comp)[::-1][:N_DONUT]
    rest_idx = np.argsort(abs_comp)[::-1][N_DONUT:]
    d_labels = [tickers[i] for i in top_idx]
    d_vals   = [abs_comp[i] for i in top_idx]
    if len(rest_idx) > 0:
        d_labels.append("Others")
        d_vals.append(float(abs_comp[rest_idx].sum()))
    pie_colors  = list(sns.color_palette("muted", N_DONUT)) + ["#666666"]
    wedge_props = dict(width=0.5, edgecolor="#0e1117", linewidth=1.5)
    _, texts, autotexts = ax5.pie(
        d_vals, labels=d_labels, autopct="%1.1f%%",
        colors=pie_colors[:len(d_vals)], startangle=90,
        wedgeprops=wedge_props, pctdistance=0.75
    )
    for t  in texts:     t.set_color("white");  t.set_fontsize(7)
    for at in autotexts: at.set_color("white"); at.set_fontsize(7)
    ax5.set_title("Component VaR Share (%)\n(Risk contribution per asset)",
                  color="white", fontsize=11)

    plt.suptitle(
        f"NEPSE Portfolio VaR Analysis  |  NPR {portfolio_val/1e7:.2f} Cr  |  "
        f"{confidence*100:.0f}% Confidence  |  {hlbl} Horizon",
        color="white", fontsize=14, fontweight="bold", y=0.98
    )
    plt.subplots_adjust(top=0.92, hspace=0.4, wspace=0.4, bottom=0.05)
    _tag        = f"_{csv_stem}" if csv_stem else ""
    output_path = _SCRIPT_DIR / f"nepse_portfolio_var{_tag}_{date.today().strftime('%Y%m%d')}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"\nPlot saved → {output_path}")
    return fig

# ── 11b. Performance Charts ────────────────────────────────────────────────────
def plot_performance(port_returns: pd.Series, performance: dict, portfolio_val: float,
                     csv_stem=None):
    sns.set_theme(style="darkgrid", palette="muted")
    fig = plt.figure(figsize=(20, 12))
    fig.patch.set_facecolor("#0e1117")
    gs  = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[1.3, 1])

    cumulative = performance["cumulative"]
    cum_pct    = (cumulative - 1) * 100

    # Prepend a 0% starting point one business day before the first return
    # so the line always begins at exactly 0% on the left edge.
    start_date = port_returns.index[0] - pd.tseries.offsets.BDay(1)
    zero_point = pd.Series([0.0], index=[start_date])
    cum_pct_plot = pd.concat([zero_point, cum_pct])

    # ── Panel 1: Cumulative return (top, full width) ───────────────────────
    ax1 = fig.add_subplot(gs[0, :])
    ax1.set_facecolor("#1a1d27")
    ax1.plot(cum_pct_plot.index, cum_pct_plot.values, color="#4fc3f7", lw=1.8, zorder=4,
              label="Cumulative Return")
    ax1.fill_between(cum_pct_plot.index, cum_pct_plot.values, 0,
                      where=(cum_pct_plot.values >= 0), color="#66bb6a", alpha=0.3,
                      interpolate=True)
    ax1.fill_between(cum_pct_plot.index, cum_pct_plot.values, 0,
                      where=(cum_pct_plot.values < 0), color="#ef5350", alpha=0.3,
                      interpolate=True)
    ax1.axhline(0, color="#888888", lw=0.8)

    dd_date  = performance["max_drawdown_date"]
    peak_date = cumulative.loc[:dd_date].idxmax()
    ax1.axvspan(peak_date, dd_date, color="#ffb74d", alpha=0.2,
                label=f"Max Drawdown  ({performance['max_drawdown']*100:.2f}%)")

    worst_date = performance["worst_day_date"]
    ax1.scatter([worst_date], [cum_pct.loc[worst_date]], color="#ff1744",
                s=70, zorder=5, label="Worst Single Day")

    ax1.set_title("Cumulative Return — Static Portfolio (280-Day)",
                  color="white", fontsize=13, pad=10)
    ax1.set_ylabel("Cumulative Return (%)", color="#cccccc")
    ax1.tick_params(colors="#aaaaaa")
    leg1 = ax1.legend(loc="upper left", framealpha=0.2, labelcolor="white", fontsize=9)
    leg1.get_frame().set_edgecolor("#555555")

    # ── Panel 2: Rolling 20-day annualized volatility (bottom left) ────────
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_facecolor("#1a1d27")
    roll_vol = port_returns.rolling(20).std() * np.sqrt(TRADING_DAYS_YEAR) * 100
    ax2.plot(roll_vol.index, roll_vol.values, color="#ffa726", lw=1.5)
    avg_vol = roll_vol.mean()
    ax2.axhline(avg_vol, color="#ffffff", lw=1, ls="--",
                label=f"Average: {avg_vol:.1f}%")
    ax2.set_title("Rolling 20-Day Annualized Volatility", color="white", fontsize=12)
    ax2.set_ylabel("Annualized Vol (%)", color="#cccccc")
    ax2.tick_params(colors="#aaaaaa")
    ax2.tick_params(axis="x", rotation=15)
    leg2 = ax2.legend(framealpha=0.2, labelcolor="white", fontsize=8)
    leg2.get_frame().set_edgecolor("#555555")

    # ── Panel 3a/3b: Monthly return bar + daily-return box plot ────────────
    month_groups  = port_returns.groupby(port_returns.index.to_period("M"))
    month_periods = sorted(month_groups.groups.keys())
    month_labels  = [p.strftime("%b %y") for p in month_periods]

    # Panel 3a: Monthly Returns bar chart (bottom middle)
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.set_facecolor("#1a1d27")
    monthly_rets = [((1 + month_groups.get_group(p)).prod() - 1) * 100
                     for p in month_periods]
    bar_colors = ["#26a69a" if v >= 0 else "#ef5350" for v in monthly_rets]
    ax3.bar(range(len(month_periods)), monthly_rets, color=bar_colors, edgecolor="none")
    ax3.axhline(0, color="white", lw=1, ls="--")
    ax3.set_xticks(range(len(month_periods)))
    ax3.set_xticklabels(month_labels)
    ax3.set_title("Monthly Return", color="white", fontsize=12)
    ax3.set_ylabel("Monthly Return (%)", color="#cccccc")
    ax3.tick_params(colors="#aaaaaa", axis="x", labelsize=8, rotation=45)
    ax3.tick_params(colors="#aaaaaa", axis="y")

    # Panel 3b: Daily return distribution box plot (bottom right)
    ax4 = fig.add_subplot(gs[1, 2])
    ax4.set_facecolor("#1a1d27")
    box_data = [month_groups.get_group(p).values * 100 for p in month_periods]
    bp = ax4.boxplot(
        box_data, whis=(0, 100), patch_artist=True,
        positions=range(len(month_periods)), widths=0.6,
        medianprops=dict(color="white", lw=1.5),
        whiskerprops=dict(color="#cccccc"),
        capprops=dict(color="#cccccc"),
    )
    for i, box in enumerate(bp["boxes"]):
        median = np.median(box_data[i])
        color  = "#26a69a" if median >= 0 else "#ef5350"
        box.set_facecolor(color)
        box.set_edgecolor(color)
        box.set_alpha(0.85)
    ax4.axhline(0, color="white", lw=1, ls="--")
    ax4.set_xticks(range(len(month_periods)))
    ax4.set_xticklabels(month_labels)
    ax4.set_title("Daily Return Distribution per Month", color="white", fontsize=12)
    ax4.set_ylabel("Daily Return (%)", color="#cccccc")
    ax4.tick_params(colors="#aaaaaa", axis="x", labelsize=8, rotation=45)
    ax4.tick_params(colors="#aaaaaa", axis="y")

    plt.suptitle(
        f"NEPSE Portfolio Performance Analysis  |  NPR {portfolio_val/1e7:.2f} Cr  |  "
        f"Static Weights, 280-Day Lookback",
        color="white", fontsize=14, fontweight="bold", y=0.98
    )
    plt.subplots_adjust(top=0.92, hspace=0.35, wspace=0.3, bottom=0.08)
    _tag        = f"_{csv_stem}" if csv_stem else ""
    output_path = _SCRIPT_DIR / f"nepse_performance_chart{_tag}_{date.today().strftime('%Y%m%d')}.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"Performance chart saved → {output_path}")
    return fig, output_path

# ── Data Pipeline ────────────────────────────────────────────────────────────
def run_data_pipeline(csv_path: Path):
    """Ensure nepse_data/TICKER.csv is current for every ticker in the portfolio.

    Steps:
      1. Read all listed non-CEMF tickers from the portfolio CSV.
      2. Classify each as NEW (no file), STALE (file behind last trading day), or OK.
      3. Download all NEW + STALE tickers in one pass.
      4. Update NEPSE_MF_INDEX.csv with the same logic.
    """
    try:
        from download_nepse_data import (
            read_portfolio_tickers, is_stale, make_session, fetch_company_map,
            download_all, fetch_mf_index, fetch_new_mf_rows, merge_and_save,
            DELAY_SEC, DATA_DIR as _DD,
        )
        import time as _time
    except ImportError:
        print("  download_nepse_data.py not found — skipping data pipeline.\n")
        return

    sep = "─" * 58
    print(f"\n{sep}")
    print("  DATA PIPELINE  (checking / downloading price data)")
    print(f"{sep}\n")

    _DD.mkdir(exist_ok=True)

    # Step 1 — read tickers from the chosen portfolio CSV
    tickers = read_portfolio_tickers(csv_path)
    if not tickers:
        print("  No tickers found in portfolio CSV — skipping data pipeline.\n")
        return
    print(f"  {len(tickers)} non-CEMF listed tickers in portfolio\n")

    # Step 2 — classify each ticker
    new_t, stale_t, fresh_t = [], [], []
    for t in tickers:
        p = _DD / f"{t}.csv"
        if not p.exists():
            new_t.append(t)
        else:
            stale, _ = is_stale(p)
            (stale_t if stale else fresh_t).append(t)

    for t in new_t:
        print(f"  NEW TICKER: {t} — downloading …")

    to_dl = new_t + stale_t

    # Step 4 preview — also check the MF index
    mf_path          = _DD / "NEPSE_MF_INDEX.csv"
    mf_stale, mf_latest = is_stale(mf_path)

    # Connect only when something actually needs fetching
    session = xsrf = cmap = None
    if to_dl or mf_stale:
        if not to_dl:
            print(f"  All {len(fresh_t)} tickers are up to date.")
        else:
            print(f"  {len(fresh_t)} OK,  {len(stale_t)} stale,  {len(new_t)} new\n")
        print("Connecting to sharesansar.com …")
        try:
            session, xsrf = make_session()
            if not xsrf:
                raise RuntimeError("Could not obtain XSRF token.")
            print(f"  Session ready\n")
        except Exception as e:
            print(f"  ERROR: {e}\n  Skipping downloads — model will use cached data.\n")
    else:
        print(f"  All {len(fresh_t)} tickers are up to date.")

    # Step 3 — download NEW + STALE tickers
    n_upd = n_dl = n_fail = 0
    if to_dl and session:
        print("Fetching company list …")
        try:
            cmap = fetch_company_map(session)
        except Exception as e:
            print(f"  ERROR fetching company map: {e}\n")
            cmap = {}

        if cmap:
            _, updated, downloaded, failed, not_found = download_all(
                to_dl, session, xsrf, cmap, force=False,
            )
            n_upd  = len(updated)
            n_dl   = len(downloaded)
            n_fail = len(failed) + len(not_found)

    # Step 4 — MF index
    if mf_stale and session:
        _time.sleep(DELAY_SEC)
        try:
            if mf_path.exists() and mf_latest is not None:
                print(f"\nUpdating NEPSE_MF_INDEX.csv (since {mf_latest}) …")
                mf_new = fetch_new_mf_rows(session, xsrf, mf_latest)
                if mf_new.empty:
                    print("  ✓ fresh  (no new rows since last update)")
                else:
                    merge_and_save(mf_path, mf_new)
                    print(f"  ✓ updated  (+{len(mf_new)} rows → "
                          f"{mf_new['Date'].iloc[-1].date()})")
            else:
                print(f"\nDownloading NEPSE_MF_INDEX.csv …")
                mf_df = fetch_mf_index(session, xsrf)
                if mf_df.empty:
                    print("  ✗  No data returned")
                else:
                    mf_df.to_csv(mf_path, index=False, date_format="%Y-%m-%d")
                    print(f"  ✓  {len(mf_df)} rows saved")
        except Exception as e:
            print(f"  ✗  MF index error: {e}")
    elif not mf_stale:
        print(f"\n  NEPSE_MF_INDEX.csv  ✓ fresh  ({mf_latest})")

    # Summary
    print(f"\n  Data pipeline complete:")
    print(f"    Fresh (skipped) : {len(fresh_t):>3} tickers")
    print(f"    Updated         : {n_upd:>3} tickers")
    print(f"    New downloads   : {n_dl:>3} tickers")
    print(f"    Failed          : {n_fail:>3} tickers")
    print()


# ── Terminal Report PDF ───────────────────────────────────────────────────────
def build_terminal_report(
    report_date_str, csv_name,
    initial_total_val, adjusted_val,
    tickers, weights, returns_df,
    cemf_list, not_on_sharesansar, thin_data_warnings,
    port_mu, port_vol, lw_shrinkage,
    var_results_1d, comp_var_1d, comp_pct_1d,
    garch_data, output_path,
):
    """Structured 4-page report of all terminal output, formatted via reportlab."""
    try:
        from reportlab.platypus import (
            SimpleDocTemplate, Paragraph, Table, TableStyle,
            Spacer, HRFlowable, PageBreak,
        )
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib import colors
        from reportlab.lib.units import cm
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.enums import TA_LEFT, TA_RIGHT, TA_CENTER
        from reportlab.pdfgen import canvas as rl_canvas
    except ImportError:
        print("  reportlab not available — terminal report skipped.")
        return

    import math

    # ── Colours ────────────────────────────────────────────────────────────────
    TEAL  = colors.HexColor("#1F9E7A")
    LT    = colors.HexColor("#D6EDE7")   # light teal — highlight rows
    ORANGE = colors.HexColor("#E87722")
    DARK  = colors.HexColor("#1A1A1A")
    MID   = colors.HexColor("#555555")
    RULE  = colors.HexColor("#CCCCCC")
    ALT   = colors.HexColor("#F7F7F7")
    W, H  = A4

    dt       = datetime.strptime(report_date_str, "%Y%m%d")
    date_str = dt.strftime("%d %B %Y")

    # ── Paragraph style factory ────────────────────────────────────────────────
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

    sCT   = PS("CT",  bold=True,  size=20, color=TEAL,  sba=3)
    sCS   = PS("CS",  size=13, color=MID,  sba=8)
    sH1   = PS("H1",  bold=True,  size=12, color=TEAL,  sba=2, sbb=10)
    sH2   = PS("H2",  bold=True,  size=10, color=DARK,  sba=2, sbb=5)
    sMeta = PS("MT",  size=9,  color=DARK, sba=4)
    sBody = PS("BD",  size=9,  color=MID,  sba=3, lead=14)
    sWarn = PS("WN",  size=8.5, color=ORANGE, sba=2)

    # ── NPR formatter ──────────────────────────────────────────────────────────
    def F(v):
        a = abs(v)
        if a >= 1e7: return f"NPR {v/1e7:.2f} Cr"
        if a >= 1e5: return f"NPR {v/1e5:.1f} L"
        return f"NPR {v:,.0f}"

    # ── Table builder ──────────────────────────────────────────────────────────
    def _T(data, widths, hi_rows=(), last_bold=False, hi2_row=None, right_cols=()):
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
                cmds.append(("BACKGROUND", (0,r), (-1,r), LT))
        if hi2_row is not None and 1 <= hi2_row < n:
            cmds.append(("BACKGROUND", (0,hi2_row), (-1,hi2_row), LT))
        if last_bold and n > 1:
            cmds.extend([
                ("FONTNAME",   (0,n-1), (-1,n-1), "Helvetica-Bold"),
                ("BACKGROUND", (0,n-1), (-1,n-1), LT),
            ])
        t = Table(data, colWidths=widths, repeatRows=1)
        t.setStyle(TableStyle(cmds))
        return t

    # ── Footer canvas with "Page X of Y" ──────────────────────────────────────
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
                    f"NEPSE Portfolio Risk Report — {date_str}")
                self.drawRightString(W - 2*cm, 1.2*cm,
                    f"Page {self._pageNumber} of {tot}")
                self.restoreState()
                rl_canvas.Canvas.showPage(self)
            rl_canvas.Canvas.save(self)

    # ── Document ───────────────────────────────────────────────────────────────
    doc   = SimpleDocTemplate(
        str(output_path), pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm,  bottomMargin=2.5*cm,
    )
    story = []
    sp  = lambda h=0.2: Spacer(1, h * cm)
    thr = lambda: HRFlowable(width="100%", thickness=1.2, color=TEAL, spaceAfter=4)
    hr  = lambda: HRFlowable(width="100%", thickness=0.5, color=RULE, spaceAfter=3)

    def sec(title):
        story.append(Paragraph(title, sH1))
        story.append(thr())
        story.append(sp(0.1))

    # ══════════════════════════════════════════════════════════════════════════
    # PAGE 1 — Cover  +  Portfolio Detected  +  Zero-Return Table
    # ══════════════════════════════════════════════════════════════════════════
    story += [
        Paragraph("NEPSE PORTFOLIO RISK ANALYSIS", sCT),
        Paragraph("Terminal Report", sCS),
        sp(0.3),
    ]
    for line in [
        f"<b>Date:</b>  {date_str}",
        f"<b>Portfolio:</b>  {csv_name}",
        f"<b>Confidence:</b>  99%     |     <b>Lookback:</b>  {LOOKBACK_SHORT} days",
        "<b>Models:</b>  Parametric · Historical · Monte Carlo · GARCH(1,1)-t",
        "<b>Generated by:</b>  NEPSE VaR Model v1.0",
    ]:
        story.append(Paragraph(line, sMeta))
    story += [sp(0.25), thr(), sp(0.25)]

    # — Section 1: Portfolio Detected ————————————————————————————————————————
    sec("1.  Portfolio Detected")
    date_range = (f"{returns_df.index[0].date()}  →  {returns_df.index[-1].date()}")
    excl_val   = initial_total_val - adjusted_val
    ex_pct     = excl_val / initial_total_val * 100 if initial_total_val else 0

    story.append(_T(
        [
            ["Parameter", "Value"],
            ["Portfolio file",             csv_name],
            ["Total portfolio value",      F(initial_total_val)],
            ["Excluded (thin / unlisted)", f"{F(excl_val)}  ({ex_pct:.1f}%)"],
            ["Adjusted value in model",    F(adjusted_val)],
            ["Tickers in model",           f"{len(tickers)} stocks"],
            ["Lookback window",            date_range],
            ["Ledoit-Wolf shrinkage",      f"{lw_shrinkage:.4f}"],
        ],
        [7*cm, 10*cm],
    ))
    story.append(sp(0.2))

    if cemf_list:
        story.append(Paragraph(
            f"<b>CEMF tickers</b> (proxied with MF sub-index returns + noise):  "
            f"{', '.join(sorted(cemf_list))}",
            sBody,
        ))
    if not_on_sharesansar:
        story.append(Paragraph(
            f"<b>⚠  Not found on ShareSansar:</b>  "
            f"{', '.join(sorted(not_on_sharesansar))}",
            sWarn,
        ))
    if thin_data_warnings:
        story += [sp(0.1), Paragraph("<b>⚠  Thin Data — Excluded from Model</b>", sH2)]
        for ticker, rows in thin_data_warnings:
            story.append(Paragraph(
                f"⚠  {ticker}: only {rows} rows "
                f"(need ≥ {LOOKBACK_SHORT}) — excluded from model",
                sWarn,
            ))
    story.append(sp(0.35))

    # — Section 2: Zero-Return Frequency ————————————————————————————————————
    sec("2.  Zero-Return Frequency  (Illiquidity check — flag ≥ 15%)")
    n_days  = len(returns_df)
    zr_pct  = (returns_df == 0).sum() / n_days * 100
    zr_sort = zr_pct.sort_values(ascending=False)

    zr_data = [["Ticker", "Zero Days", "% of Days", "Status"]]
    for tkr, pct in zr_sort.items():
        zdays = int(round(pct / 100 * n_days))
        zr_data.append([tkr, str(zdays), f"{pct:.1f}%",
                        "⚠ ILLIQUID" if pct >= 15 else "OK"])

    n_zr = len(zr_data)
    zr_cmds = [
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
        ("ALIGN",         (1,0),  (2,-1),  "RIGHT"),
    ]
    for i in range(1, n_zr):
        if i % 2 == 0:
            zr_cmds.append(("BACKGROUND", (0,i), (-1,i), ALT))
        pv = float(zr_data[i][2].rstrip("%"))
        col = ORANGE if pv >= 15 else TEAL
        zr_cmds.append(("TEXTCOLOR", (3,i), (3,i), col))
        if pv >= 15:
            zr_cmds.append(("FONTNAME",  (3,i), (3,i), "Helvetica-Bold"))
    zr_tbl = Table(zr_data, colWidths=[5*cm, 3*cm, 3*cm, 4*cm], repeatRows=1)
    zr_tbl.setStyle(TableStyle(zr_cmds))
    story.append(zr_tbl)

    # ══════════════════════════════════════════════════════════════════════════
    # PAGE 2 — Daily VaR Summary  +  1-Day Component VaR
    # ══════════════════════════════════════════════════════════════════════════
    story.append(PageBreak())
    sec("3.  Daily VaR Summary  (99% Confidence, 1-Day Horizon)")

    ann_vol = port_vol * math.sqrt(TRADING_DAYS_YEAR) * 100
    story.append(_T(
        [
            ["Metric", "Value"],
            ["Portfolio value",   F(adjusted_val)],
            ["Daily mean return", f"{port_mu*100:+.4f}%  ({F(port_mu*adjusted_val)})"],
            ["Daily volatility",  f"{port_vol*100:.4f}%  ({F(port_vol*adjusted_val)})"],
            ["Annual volatility", f"{ann_vol:.2f}%  ({TRADING_DAYS_YEAR}d/yr convention)"],
        ],
        [7*cm, 10*cm],
    ))
    story.append(sp(0.25))

    var_rows = [["Method", "VaR (NPR)", "VaR (%)"]]
    for name, key in [("Parametric", "parametric"), ("Historical", "historical"),
                      ("Monte Carlo", "monte_carlo")]:
        v = var_results_1d[key]
        var_rows.append([name, F(v), f"{v/adjusted_val*100:.3f}%"])
    es1 = var_results_1d["expected_shortfall"]
    var_rows.append(["Expected Shortfall (ES / CVaR)", F(es1), f"{es1/adjusted_val*100:.3f}%"])
    story.append(_T(var_rows, [7*cm, 6*cm, 4*cm], hi2_row=4, right_cols=(1, 2)))
    story.append(sp(0.35))

    # — Section 4: 1-Day Component VaR ──────────────────────────────────────
    sec("4.  Component VaR Breakdown  (Parametric, 1-Day, 99%)")
    abs_cv1 = np.abs(comp_var_1d)
    srt1    = np.argsort(abs_cv1)[::-1]
    tot_cv1 = abs_cv1.sum()

    cv1_rows = [["Rank", "Ticker", "Weight", "Comp VaR (NPR)", "Risk Share"]]
    for rank, idx in enumerate(srt1, 1):
        cv1_rows.append([
            str(rank),
            tickers[idx],
            f"{weights[idx]*100:.2f}%",
            F(abs_cv1[idx]),
            f"{abs_cv1[idx]/tot_cv1*100:.2f}%",
        ])
    cv1_rows.append(["", "TOTAL", "100.00%", F(tot_cv1), "100.00%"])
    story.append(_T(cv1_rows, [1.3*cm, 3*cm, 2.7*cm, 6*cm, 4*cm],
                    hi_rows=range(1, 6), last_bold=True, right_cols=(2, 3, 4)))

    # ══════════════════════════════════════════════════════════════════════════
    # PAGE 3 — GARCH Model  +  Fitted Parameters  +  Interpretation
    # ══════════════════════════════════════════════════════════════════════════
    story.append(PageBreak())
    sec("5.  GARCH(1,1)-t Model  (21-Day, 99%)")

    gp    = garch_data["params"]
    gd    = garch_data["derived"]
    gvr   = garch_data["var_results"]
    al    = gp["alpha"];   be = gp["beta"];  nu = gp["nu"]
    ps    = gd["persistence"]
    lr    = gd["long_run_vol"]
    cv    = gd["current_vol"]
    hl    = gd["half_life"]
    portv = garch_data["portfolio_value"]
    n_obs = garch_data["n_obs"]
    nsims = garch_data.get("n_sims", 100_000)

    lr_str = f"{lr*100:.3f}%/day" if lr is not None else "N/A"
    hl_str = f"{hl:.1f} days" if hl != float("inf") else "∞"

    story.append(_T(
        [
            ["Property",         "Value"],
            ["Portfolio value",  F(portv)],
            ["Observations",     str(n_obs)],
            ["Confidence",       "99%"],
            ["Horizon",          "21 trading days  (~1 calendar month)"],
            ["Simulations",      f"{nsims:,}"],
        ],
        [7*cm, 10*cm],
    ))
    story.append(sp(0.25))

    story.append(Paragraph("<b>Fitted Parameters</b>", sH2))
    story.append(_T(
        [
            ["Parameter",              "Value",           "Interpretation"],
            ["mu  (daily mean %)",     f"{gp['mu']:.6f}", "Expected daily return (× 100 = %)"],
            ["omega",                  f"{gp['omega']:.6f}", "Long-run variance floor"],
            ["alpha  (shock)",         f"{al:.4f}",       "Reactivity to yesterday's shock²"],
            ["beta  (persistence)",    f"{be:.4f}",       "Persistence of conditional variance"],
            ["nu  (tail d.f.)",        f"{nu:.4f}",       "Student-t tail thickness (lower = fatter)"],
            ["alpha + beta",           f"{ps:.6f}",       "Overall GARCH persistence"],
            ["Vol half-life",          hl_str,            "Days for shock to decay to half impact"],
            ["Long-run daily vol",     lr_str,            "Unconditional daily volatility"],
            ["Current cond. vol",      f"{cv*100:.3f}%/day", "Today's estimated daily volatility"],
        ],
        [5*cm, 3.5*cm, 8.5*cm],
    ))
    story.append(sp(0.3))

    # Narrative interpretation
    story.append(Paragraph("<b>Parameter Interpretation</b>", sH2))
    react = ("highly reactive" if al > 0.15 else
             "moderately reactive" if al > 0.08 else "slow to react")
    pdesc = ("highly persistent — volatility clusters span weeks" if be > 0.85 else
             "moderately persistent — clusters span several days" if be > 0.70
             else "low persistence — volatility reverts quickly")
    tdesc = ("very fat tails — extreme moves far more likely than a normal distribution"
             if nu < 5 else
             "fat tails — heavier than a normal distribution" if nu < 10
             else "moderately fat tails")
    hl_d  = f"~{hl:.0f}" if hl != float("inf") else "∞"

    for para in [
        f"<b>Alpha = {al:.4f}  →  Shock reactivity.</b>  Volatility is {react} to daily "
        f"return shocks on NEPSE. A large move today scales tomorrow's forecast variance "
        f"by +{al*100:.1f}× that shock².",

        f"<b>Beta = {be:.4f}  →  Persistence.</b>  {pdesc.capitalize()}. "
        f"Shocks take {hl_d} trading days to decay to half their initial impact.",

        f"<b>Nu = {nu:.2f}  →  Tail fatness.</b>  {tdesc.capitalize()}. "
        f"A normal-distribution VaR would underestimate tail risk on NEPSE.",
    ]:
        story += [Paragraph(para, sBody), sp(0.1)]

    if ps > 0.95:
        story.append(Paragraph(
            f"<b>⚠  Regime risk:  Persistence = {ps:.4f} &gt; 0.95.</b>  "
            "Once NEPSE volatility spikes, it tends to stay elevated for weeks. "
            "This self-reinforcing behaviour is consistent with volatility clustering.",
            sWarn,
        ))

    # ══════════════════════════════════════════════════════════════════════════
    # PAGE 4 — 21-Day VaR Comparison  +  Risk Interpretation  +  Component VaR 21d
    # ══════════════════════════════════════════════════════════════════════════
    story.append(PageBreak())
    sec("6.  21-Day VaR Comparison  (99% Confidence, 21-Day Horizon)")

    gv    = gvr["garch"];  gn = gvr["naive"];  gh = gvr["hist"];  ge = gvr["es"]
    gv_b  = gv if gv else 1
    d_in  = garch_data.get("daily_var_input", 0)

    cmp_rows = [["Method", "VaR (NPR)", "VaR (%)", "vs GARCH"]]
    for name, val, vs in [
        ("GARCH(1,1)-t",            gv, "—"),
        ("Naïve √21  (parametric)", gn, f"{gn/gv_b:.2f}×"),
        ("Historical  (21-day)",    gh, f"{gh/gv_b:.2f}×"),
        ("ES / CVaR  (GARCH)",      ge, f"{ge/gv_b:.2f}×"),
    ]:
        pct = val / portv * 100 if portv else 0
        cmp_rows.append([name, F(val), f"{pct:.3f}%", vs])
    if d_in > 0:
        cmp_rows.append([
            "Daily VaR  (1-day ref)", F(d_in),
            "1-day", f"ratio: {gv/d_in:.2f}×",
        ])
    story.append(_T(cmp_rows, [6*cm, 5*cm, 3*cm, 3*cm],
                    hi_rows=(1,), hi2_row=4, right_cols=(1, 2, 3)))
    story.append(sp(0.35))

    # — Section 7: Risk Interpretation ──────────────────────────────────────
    sec("7.  Risk Interpretation")
    dir_word = "above" if cv > (lr or 0) else "below"
    hi_lo    = "higher" if gv > gn else "lower"
    diff_pct = abs(gv - gn) / gn * 100 if gn else 0
    regime   = "stressed" if cv > (lr or 0) else "calm"
    gv_pct   = gv / portv * 100 if portv else 0
    ge_pct   = ge / portv * 100 if portv else 0

    for para in [
        f"Over any <b>21-trading-day window</b> (~1 calendar month), the GARCH(1,1)-t model "
        f"estimates a <b>1% probability</b> of the portfolio losing more than "
        f"<b>{F(gv)}</b> ({gv_pct:.2f}% of NAV).",

        f"If that worst-1% scenario occurs, the <b>Expected Shortfall (CVaR)</b> — "
        f"the average loss in the tail — is <b>{F(ge)}</b> ({ge_pct:.2f}% of NAV).",

        f"The model captures two features absent from simpler approaches: "
        f"(1) <b>Volatility clustering</b> — persistence = {ps:.4f}, meaning NEPSE "
        f"shock effects linger for days; (2) <b>Fat tails</b> — Student-t (ν = {nu:.1f}) "
        f"gives more probability to extreme moves than a normal distribution.",

        f"<b>Current regime:</b>  Conditional volatility is {cv*100:.3f}%/day, which is "
        f"{dir_word} the long-run average ({lr_str}).  The 21-day forecast starts "
        f"from a <b>{regime}</b> volatility regime.",

        f"<b>GARCH vs. naïve √21:</b>  The GARCH VaR is {hi_lo} than the naïve "
        f"√21-scaled parametric estimate by {diff_pct:.1f}%.  The GARCH figure is more "
        f"reliable because it conditions on current volatility rather than the historical average.",
    ]:
        story += [Paragraph(para, sBody), sp(0.1)]
    story.append(sp(0.25))

    # — Section 8: 21-Day Component VaR ─────────────────────────────────────
    sec("8.  Component VaR Breakdown  (21-Day GARCH-Adjusted, 99%)")
    cv21    = np.array(garch_data["comp_var_21d"])
    w21     = np.array(garch_data["weights"])
    t21     = garch_data["tickers"]
    abs_cv2 = np.abs(cv21)
    srt2    = np.argsort(abs_cv2)[::-1]
    tot_cv2 = abs_cv2.sum()

    cv2_rows = [["Rank", "Ticker", "Weight", "Comp VaR 21d (NPR)", "Risk Share"]]
    for rank, idx in enumerate(srt2, 1):
        cv2_rows.append([
            str(rank),
            t21[idx],
            f"{w21[idx]*100:.2f}%",
            F(abs_cv2[idx]),
            f"{abs_cv2[idx]/tot_cv2*100:.2f}%",
        ])
    cv2_rows.append(["", "TOTAL", "100.00%", F(tot_cv2), "100.00%"])
    story.append(_T(cv2_rows, [1.3*cm, 3*cm, 2.7*cm, 6*cm, 4*cm],
                    hi_rows=range(1, 6), last_bold=True, right_cols=(2, 3, 4)))

    # ── Build ──────────────────────────────────────────────────────────────────
    doc.build(story, canvasmaker=_FC)
    print(f"Terminal report saved → {output_path}")


# ── Performance Report PDF ─────────────────────────────────────────────────────
def build_performance_report(
    report_date_str, csv_name, portfolio_val, tickers,
    performance, port_returns, chart_path, output_path,
):
    """Standalone 2-page PDF: hypothetical static-portfolio performance summary
    (page 1) + charts (page 2)."""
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
        print("  reportlab not available — performance report skipped.")
        return

    TEAL   = colors.HexColor("#1F9E7A")
    LT     = colors.HexColor("#D6EDE7")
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

    sCT   = PS("CT",  bold=True,  size=20, color=TEAL,  sba=3)
    sCS   = PS("CS",  size=13, color=MID,  sba=8)
    sH1   = PS("H1",  bold=True,  size=12, color=TEAL,  sba=2, sbb=10)
    sMeta = PS("MT",  size=9,  color=DARK, sba=4)
    sWarnBody = PS("WB", size=8.5, color=DARK, sba=2, lead=13)

    def F(v):
        a = abs(v)
        if a >= 1e7: return f"NPR {v/1e7:.2f} Cr"
        if a >= 1e5: return f"NPR {v/1e5:.1f} L"
        return f"NPR {v:,.0f}"

    def _T(data, widths, hi_rows=(), right_cols=()):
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
                cmds.append(("BACKGROUND", (0,r), (-1,r), LT))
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
                    f"NEPSE Portfolio Performance Report — {date_str}")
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

    p = performance
    n = p["n_days"]

    # ══════════════════════════════════════════════════════════════════════════
    # PAGE 1 — Performance Summary
    # ══════════════════════════════════════════════════════════════════════════
    story += [
        Paragraph("HYPOTHETICAL PERFORMANCE ANALYSIS", sCT),
        Paragraph("Static Portfolio — Current Weights Applied to 280-Day History", sCS),
        sp(0.3),
    ]
    for line in [
        f"<b>Date:</b>  {date_str}",
        f"<b>Portfolio:</b>  {csv_name}",
        f"<b>Portfolio Value:</b>  {F(portfolio_val)}",
    ]:
        story.append(Paragraph(line, sMeta))
    story += [sp(0.2)]

    # — Disclaimer box —
    disclaimer = (
        "<b>IMPORTANT:</b>  This analysis assumes the current portfolio "
        "composition was held unchanged for the entire 280-day period. Actual "
        "fund performance will differ because positions are actively managed. "
        "This is a hypothetical analysis for risk measurement purposes only."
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

    # — Section: Portfolio Summary —
    sec("1.  Portfolio Summary")
    story.append(_T(
        [
            ["Parameter", "Value"],
            ["Period",          f"{p['start_date'].date()}  →  {p['end_date'].date()}"],
            ["Portfolio value", F(portfolio_val)],
            ["Positions",       f"{len(tickers)} stocks"],
            ["Lookback window", f"{n} trading days"],
        ],
        [7*cm, 10*cm],
    ))
    story.append(sp(0.3))

    # — Section: Return Metrics —
    sec("2.  Return Metrics")
    ar_col   = GREEN if p["annual_return"] >= 0 else RED
    ret_rows = [
        ["Metric", "Value"],
        ["Annualized Return",     f"{p['annual_return']*100:+.2f}%"],
        ["Annualized Volatility", f"{p['annual_vol']*100:.2f}%"],
        ["Sharpe Ratio",          f"{p['sharpe']:.2f}  (0% risk-free rate)"],
    ]
    ret_tbl = _T(ret_rows, [7*cm, 10*cm])
    ret_tbl.setStyle(TableStyle([
        ("TEXTCOLOR", (1,1), (1,1), ar_col),
    ]))
    story += [ret_tbl, sp(0.3)]

    # — Section: Risk Metrics —
    sec("3.  Risk Metrics")
    breach_pct = p["var_breaches"] / n * 100
    risk_rows = [
        ["Metric", "Value"],
        ["Max Drawdown",       f"{p['max_drawdown']*100:.2f}%   ({F(p['max_drawdown']*portfolio_val)})"],
        ["Max Drawdown Date",  f"{p['max_drawdown_date'].date()}"],
        ["Worst Single Day",   f"{p['worst_day_return']*100:.2f}%   ({F(p['worst_day_return']*portfolio_val)})   [{p['worst_day_date'].date()}]"],
        ["Best Single Day",    f"{p['best_day_return']*100:+.2f}%   ({F(p['best_day_return']*portfolio_val)})   [{p['best_day_date'].date()}]"],
        ["VaR Breaches (99%)", f"{p['var_breaches']} days out of {n}  ({breach_pct:.1f}% — expected ~1%)"],
    ]
    risk_tbl = _T(risk_rows, [7*cm, 10*cm])
    risk_tbl.setStyle(TableStyle([
        ("TEXTCOLOR", (1,1), (1,1), RED),
        ("TEXTCOLOR", (1,3), (1,3), RED),
        ("TEXTCOLOR", (1,4), (1,4), GREEN),
    ]))
    story += [risk_tbl, sp(0.3)]

    # — Section: Day Distribution —
    sec("4.  Day Distribution")
    story.append(_T(
        [
            ["Category", "Days", "% of Total"],
            ["Positive days", str(p["positive_days"]), f"{p['positive_pct']:.1f}%"],
            ["Negative days", str(p["negative_days"]), f"{p['negative_days']/n*100:.1f}%"],
            ["Zero days",     str(p["zero_days"]),     f"{p['zero_days']/n*100:.1f}%"],
        ],
        [7*cm, 5*cm, 5*cm], right_cols=(1, 2),
    ))
    story.append(sp(0.3))

    # — Section: Top 5 Worst / Best Days —
    sorted_rets = port_returns.sort_values()
    cumulative  = p["cumulative"]

    def _day_rows(dates_rets):
        rows = [["Date", "Daily Return", "NPR Loss/Gain", "Cumulative Return"]]
        for dt_, ret in dates_rets.items():
            rows.append([
                str(dt_.date()),
                f"{ret*100:+.2f}%",
                F(ret * portfolio_val),
                f"{(cumulative.loc[dt_]-1)*100:+.2f}%",
            ])
        return rows

    sec("5.  Top 5 Worst Days")
    story.append(_T(_day_rows(sorted_rets.head(5)),
                    [4*cm, 4*cm, 5*cm, 4*cm], right_cols=(1, 2, 3)))
    story.append(sp(0.3))

    sec("6.  Top 5 Best Days")
    story.append(_T(_day_rows(sorted_rets.tail(5).sort_values(ascending=False)),
                    [4*cm, 4*cm, 5*cm, 4*cm], right_cols=(1, 2, 3)))

    # ══════════════════════════════════════════════════════════════════════════
    # PAGE 2 — Charts
    # ══════════════════════════════════════════════════════════════════════════
    story.append(PageBreak())
    sec("7.  Performance Charts")
    img_w = 17 * cm
    img_h = img_w * (12 / 20)   # matches the 20x12 figure aspect ratio
    story.append(Image(str(chart_path), width=img_w, height=img_h))

    doc.build(story, canvasmaker=_FC)
    print(f"Performance report saved → {output_path}")


# ── Single-Portfolio Pipeline ──────────────────────────────────────────────────
def run_var_analysis(csv_path: Path, confidence: float = CONFIDENCE,
                     horizon: int = HORIZON_DAYS) -> dict:
    """Run the full VaR / GARCH / performance pipeline for one portfolio CSV.
    Returns a dict of the generated report file paths."""
    logger     = TeeLogger()
    sys.stdout = logger

    run_data_pipeline(csv_path)

    print("Loading portfolio …")
    portfolio_df, total_val, valuation_from_prices = load_portfolio(csv_path)
    initial_total_val = total_val

    print("Detecting CEMF tickers …")
    cemf_tickers = detect_cemf_tickers(portfolio_df)

    tickers = portfolio_df["ticker"].tolist()
    weights = portfolio_df["weight"].values.copy()

    print(f"Loading NEPSE price data from {DATA_DIR} …")
    returns, not_on_sharesansar, thin_data_warnings = load_returns(
        tickers, DATA_DIR, LOOKBACK_SHORT, cemf_tickers=cemf_tickers
    )

    # Drop tickers with no price data; renormalise weights over remaining value
    available = returns.columns.tolist()
    if set(available) != set(tickers):
        portfolio_df = portfolio_df[portfolio_df["ticker"].isin(available)].copy()
        portfolio_df["weight"] = portfolio_df["valuation"] / portfolio_df["valuation"].sum()
        total_val_adj = portfolio_df["valuation"].sum()
        if total_val_adj < total_val:
            n_dropped = len(tickers) - len(available)
            print(f"  NOTE: NPR {total_val - total_val_adj:,.0f} excluded "
                  f"({n_dropped} ticker(s) with no data).")
            print(f"  Adjusted portfolio value: NPR {total_val_adj:,.2f}\n")
            total_val = total_val_adj
        tickers = portfolio_df["ticker"].tolist()
        weights = portfolio_df["weight"].values.copy()
        returns = returns[tickers]

    # PORTFOLIO DETECTED summary
    W = 66
    cemf_in_model = [t for t in portfolio_df["ticker"].tolist() if t in cemf_tickers]
    print(f"\n{'═'*W}")
    print("  PORTFOLIO DETECTED")
    print(f"{'═'*W}")
    print(f"  File              : {csv_path.name}")
    print(f"  Portfolio value   : NPR {initial_total_val:>14,.2f}")
    if total_val != initial_total_val:
        print(f"  Adjusted value    : NPR {total_val:>14,.2f}")
    print(f"  Tickers in model  : {len(tickers)}")
    print(f"  Lookback window   : {returns.index[0].date()}  →  {returns.index[-1].date()}")
    if valuation_from_prices:
        print("  Valuation source  : Computed from latest market prices "
              "(no valuation column in CSV)")
    if cemf_in_model:
        print(f"  CEMF (MF proxy)   : {', '.join(sorted(cemf_in_model))}")
    if not_on_sharesansar:
        print(f"  Not on ShareSansar: {', '.join(sorted(not_on_sharesansar))}")
    print(f"{'═'*W}\n")

    print_zero_return_table(returns)

    print("Applying Ledoit-Wolf covariance shrinkage …")
    cov_shrunk, lw_shrinkage = shrink_covariance(returns)

    print(f"Running VaR  (horizon={horizon}d, confidence={confidence*100:.0f}%) …\n")

    param_var, port_mu, port_vol = parametric_var(
        returns, weights, cov_shrunk, total_val, confidence, horizon)

    hist_var, hist_port_returns = historical_var(
        returns, weights, total_val, confidence, horizon)

    mc_var, es_val, mc_port_returns = monte_carlo_var(
        returns, weights, cov_shrunk, total_val, confidence, MC_SIMS, horizon)

    comp_var_dollar, comp_pct = component_var(
        weights, cov_shrunk, total_val, confidence)

    var_results = {
        "parametric":         param_var,
        "historical":         hist_var,
        "monte_carlo":        mc_var,
        "expected_shortfall": es_val,
    }

    print_summary(var_results, comp_var_dollar, comp_pct, tickers, weights,
                  port_mu, port_vol, total_val, confidence, horizon)

    port_returns = pd.Series(returns.values @ weights, index=returns.index)
    performance  = compute_performance(port_returns, total_val, var_results["parametric"])
    print_performance_report(performance, total_val)

    daily_fig = plot_results(hist_port_returns, mc_port_returns, var_results,
                              tickers, comp_var_dollar, comp_pct, total_val, confidence, horizon,
                              csv_stem=csv_path.stem)

    print("\n" + "═"*66)
    print("  Running GARCH(1,1)-t 21-Day VaR model ...")
    print("═"*66 + "\n")

    from nepse_var_garch import run_garch_model
    garch_fig, summary_fig, garch_data = run_garch_model(
        daily_parametric_var=param_var,
        portfolio_csv=csv_path,
        data_dir=DATA_DIR,
        skip_data_pipeline=True,
        daily_hist_var=hist_var,
        daily_mc_var=mc_var,
        daily_es_var=es_val,
        max_drawdown=performance["max_drawdown"] * total_val,
        max_drawdown_pct=performance["max_drawdown"] * 100,
    )

    today    = date.today().strftime("%Y%m%d")
    stem     = csv_path.stem
    pdf_path = _SCRIPT_DIR / f"nepse_var_report_{stem}_{today}.pdf"
    with PdfPages(pdf_path) as pdf:
        pdf.savefig(daily_fig)
        pdf.savefig(garch_fig)
        pdf.savefig(summary_fig)
    plt.close(summary_fig)
    print(f"Report saved → {pdf_path}")

    # Build terminal report PDF
    sys.stdout = logger._stdout   # restore before any PDF I/O errors surface
    term_pdf   = _SCRIPT_DIR / f"nepse_terminal_report_{stem}_{today}.pdf"
    build_terminal_report(
        report_date_str    = today,
        csv_name           = csv_path.name,
        initial_total_val  = initial_total_val,
        adjusted_val       = total_val,
        tickers            = tickers,
        weights            = weights,
        returns_df         = returns,
        cemf_list          = sorted(cemf_tickers),
        not_on_sharesansar = not_on_sharesansar,
        thin_data_warnings = thin_data_warnings,
        port_mu            = port_mu,
        port_vol           = port_vol,
        lw_shrinkage       = lw_shrinkage,
        var_results_1d     = var_results,
        comp_var_1d        = comp_var_dollar,
        comp_pct_1d        = comp_pct,
        garch_data         = garch_data,
        output_path        = term_pdf,
    )

    # Build performance report PDF
    perf_fig, chart_path = plot_performance(port_returns, performance, total_val,
                                             csv_stem=stem)
    plt.close(perf_fig)
    perf_pdf = _SCRIPT_DIR / f"nepse_performance_report_{stem}_{today}.pdf"
    build_performance_report(
        report_date_str = today,
        csv_name        = csv_path.name,
        portfolio_val   = total_val,
        tickers         = tickers,
        performance     = performance,
        port_returns    = port_returns,
        chart_path      = chart_path,
        output_path     = perf_pdf,
    )

    daily_png_path = _SCRIPT_DIR / f"nepse_portfolio_var_{stem}_{today}.png"
    garch_png_path = _SCRIPT_DIR / f"nepse_var_garch_{stem}_{today}.png"
    one_year       = garch_data.get("one_year") or {}

    return {
        "pdf_path":             pdf_path,
        "terminal_pdf_path":    term_pdf,
        "performance_pdf_path": perf_pdf,
        "daily_png_path":       daily_png_path,
        "garch_png_path":       garch_png_path,
        "performance_png_path": chart_path,
        "one_year_pdf_path":    one_year.get("pdf_path"),
        "one_year_png_path":    one_year.get("png_path"),
    }


# ── Batch Mode ──────────────────────────────────────────────────────────────────
def run_batch_mode(csv_files):
    """Run the full pipeline for every portfolio CSV in books/, collecting all
    generated reports into a single dated output folder."""
    today   = date.today().strftime("%Y-%m-%d")
    out_dir = _SCRIPT_DIR / f"reports_{today}"
    out_dir.mkdir(exist_ok=True)

    n = len(csv_files)
    print(f"\n{'═'*50}")
    print(f"  BATCH MODE — Processing {n} portfolio(s)")
    print(f"  Output folder: reports_{today}/")
    print(f"{'═'*50}\n")

    orig_stdout = sys.stdout
    succeeded, failed = [], []
    for i, csv_file in enumerate(csv_files, 1):
        print(f"[{i}/{n}]  Processing: {csv_file.name} …")
        try:
            paths = run_var_analysis(csv_path=csv_file, confidence=0.99, horizon=1)

            pdf_path             = paths["pdf_path"]
            terminal_pdf_path    = paths["terminal_pdf_path"]
            performance_pdf_path = paths["performance_pdf_path"]
            daily_png_path       = paths["daily_png_path"]
            garch_png_path       = paths["garch_png_path"]
            performance_png_path = paths["performance_png_path"]
            one_year_pdf_path    = paths.get("one_year_pdf_path")
            one_year_png_path    = paths.get("one_year_png_path")

            to_move = [pdf_path, terminal_pdf_path, performance_pdf_path,
                       daily_png_path, garch_png_path, performance_png_path]
            if one_year_pdf_path:
                to_move.append(one_year_pdf_path)
            if one_year_png_path:
                to_move.append(one_year_png_path)

            for f in to_move:
                dest = out_dir / f.name
                if dest.exists():
                    dest.unlink()
                shutil.move(str(f), str(out_dir))

            print(f"✓  {csv_file.name} — done")
            print(f"     → {pdf_path.name}")
            print(f"     → {terminal_pdf_path.name}")
            print(f"     → {performance_pdf_path.name}")
            if one_year_pdf_path:
                print(f"     → {one_year_pdf_path.name}")
            succeeded.append(csv_file.name)
        except Exception as e:
            print(f"✗  {csv_file.name} — FAILED: {e}")
            failed.append(csv_file.name)
        finally:
            sys.stdout = orig_stdout

    print(f"\n{'═'*50}")
    print("  BATCH COMPLETE")
    print(f"  Processed : {len(succeeded)} / {n} portfolios successfully")
    fail_note = f"  ({', '.join(failed)})" if failed else ""
    print(f"  Failed    : {len(failed)} portfolio(s){fail_note}")
    print(f"  Output    : reports_{today}/")
    print(f"{'═'*50}\n")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    books_dir = _SCRIPT_DIR / "books"
    if books_dir.exists():
        csv_files = sorted(books_dir.glob("*.csv"))
        if csv_files:
            run_batch_mode(csv_files)
            return  # skip single-file mode

    csv_path = find_portfolio_csv(_SCRIPT_DIR)
    run_var_analysis(csv_path)

if __name__ == "__main__":
    main()
