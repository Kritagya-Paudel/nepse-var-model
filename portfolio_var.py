"""
Multi-Asset Portfolio Value at Risk (VaR) Calculator
Methods: Parametric, Historical, Monte Carlo
Assets: AAPL, MSFT, JPM, JNJ, XOM — equal weights, $1M portfolio
"""

import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter
import seaborn as sns
from scipy import stats
import yfinance as yf
from datetime import datetime, timedelta

# ── Config ──────────────────────────────────────────────────────────────────
TICKERS       = ["AAPL", "MSFT", "JPM", "JNJ", "XOM"]
WEIGHTS       = np.array([0.20, 0.20, 0.20, 0.20, 0.20])
PORTFOLIO_VAL = 1_000_000
CONFIDENCE    = 0.99
LOOKBACK_DAYS = 756          # ~3 years of trading days
MC_SIMS       = 100_000
HORIZON_DAYS  = 1
np.random.seed(42)

# ── 1. Fetch Data ────────────────────────────────────────────────────────────
def fetch_returns(tickers, lookback_days):
    end   = datetime.today()
    start = end - timedelta(days=int(lookback_days * 1.5))
    print(f"Downloading price data for {tickers} …")
    for attempt in range(3):
        try:
            raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                              progress=False, repair=False)
            if "Close" in raw.columns.get_level_values(0):
                raw = raw["Close"]
            elif "Close" in raw.columns:
                pass  # single-ticker flat DataFrame
            raw = raw[tickers].dropna()
            if len(raw) > 10:
                break
        except Exception as e:
            if attempt == 2:
                raise RuntimeError(f"Failed to download data after 3 attempts: {e}") from e
            import time; time.sleep(2)

    returns = raw.pct_change().dropna().tail(lookback_days)
    print(f"  {len(returns)} trading days loaded  ({returns.index[0].date()} → {returns.index[-1].date()})\n")
    return returns

# ── 2. Parametric VaR (variance-covariance) ─────────────────────────────────
def parametric_var(returns, weights, portfolio_val, confidence):
    mu_vec   = returns.mean().values
    cov_mat  = returns.cov().values
    port_mu  = weights @ mu_vec
    port_vol = np.sqrt(weights @ cov_mat @ weights)
    z        = stats.norm.ppf(1 - confidence)
    var_pct  = -(port_mu + z * port_vol)
    return var_pct * portfolio_val, port_mu, port_vol

# ── 3. Historical VaR ────────────────────────────────────────────────────────
def historical_var(returns, weights, portfolio_val, confidence):
    port_returns = returns.values @ weights
    var_pct      = -np.percentile(port_returns, (1 - confidence) * 100)
    return var_pct * portfolio_val, port_returns

# ── 4. Monte Carlo VaR ───────────────────────────────────────────────────────
def monte_carlo_var(returns, weights, portfolio_val, confidence, n_sims, horizon):
    mu_vec  = returns.mean().values
    cov_mat = returns.cov().values

    # Cholesky decomposition for correlated draws
    L           = np.linalg.cholesky(cov_mat)
    z           = np.random.standard_normal((n_sims, len(weights)))
    corr_shocks = z @ L.T                        # (n_sims × n_assets)

    if horizon > 1:
        # Scale mean and vol for multi-day horizon
        sim_returns = mu_vec * horizon + corr_shocks * np.sqrt(horizon)
    else:
        sim_returns = mu_vec + corr_shocks

    port_sim_returns = sim_returns @ weights
    var_pct          = -np.percentile(port_sim_returns, (1 - confidence) * 100)
    es_pct           = -port_sim_returns[port_sim_returns <= -var_pct].mean()
    return var_pct * portfolio_val, es_pct * portfolio_val, port_sim_returns

# ── 5. Component VaR ─────────────────────────────────────────────────────────
def component_var(returns, weights, portfolio_val, confidence):
    cov_mat  = returns.cov().values
    port_vol = np.sqrt(weights @ cov_mat @ weights)
    z        = stats.norm.ppf(1 - confidence)

    # Marginal VaR = z * (Cov·w) / σ_p
    marginal = z * (cov_mat @ weights) / port_vol
    component = weights * marginal * portfolio_val  # dollar component VaR
    pct_share = component / (component.sum()) * 100
    return component, pct_share, marginal

# ── 6. Plot ───────────────────────────────────────────────────────────────────
def plot_results(hist_port_returns, mc_port_returns, var_results, tickers,
                 comp_var_dollar, comp_pct, portfolio_val, confidence):

    sns.set_theme(style="darkgrid", palette="muted")
    fig = plt.figure(figsize=(18, 12))
    fig.patch.set_facecolor("#0e1117")
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.38)

    dollar_fmt = FuncFormatter(lambda x, _: f"${x:,.0f}")
    pct_fmt    = FuncFormatter(lambda x, _: f"{x:.1%}")
    alpha      = 1 - confidence

    colors = {
        "hist": "#4fc3f7",
        "mc":   "#81c784",
        "param":"#ffb74d",
        "es":   "#f06292",
        "bar":  sns.color_palette("muted", len(tickers)),
    }

    # ── Panel A: Historical loss distribution ──────────────────────────────
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.set_facecolor("#1a1d27")
    hist_losses = -hist_port_returns * portfolio_val
    var_hist    = var_results["historical"]
    var_param   = var_results["parametric"]
    var_mc      = var_results["monte_carlo"]

    n, bins, patches = ax1.hist(hist_losses, bins=60, color=colors["hist"],
                                 alpha=0.75, edgecolor="none", density=False,
                                 label="Historical daily P&L")
    # Colour the tail red
    for patch, left in zip(patches, bins[:-1]):
        if left >= var_hist * 0.92:
            patch.set_facecolor("#ef5350")
            patch.set_alpha(0.9)

    ax1.axvline(var_hist,  color=colors["hist"],  lw=2,   ls="--",
                label=f"Historical VaR  ${var_hist:,.0f}")
    ax1.axvline(var_param, color=colors["param"], lw=2,   ls="-.",
                label=f"Parametric VaR  ${var_param:,.0f}")
    ax1.axvline(var_mc,    color=colors["mc"],    lw=2,   ls=":",
                label=f"Monte Carlo VaR ${var_mc:,.0f}")

    ax1.set_title("Historical Daily P&L Loss Distribution  (1-day, 99% VaR)",
                  color="white", fontsize=13, pad=10)
    ax1.set_xlabel("Daily Loss ($)", color="#cccccc")
    ax1.set_ylabel("Frequency", color="#cccccc")
    ax1.xaxis.set_major_formatter(dollar_fmt)
    ax1.tick_params(colors="#aaaaaa")
    leg = ax1.legend(framealpha=0.2, labelcolor="white", fontsize=9)
    leg.get_frame().set_edgecolor("#555555")

    # ── Panel B: Monte Carlo loss distribution ─────────────────────────────
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.set_facecolor("#1a1d27")
    mc_losses = -mc_port_returns * portfolio_val
    es_val    = var_results["expected_shortfall"]

    ax2.hist(mc_losses, bins=80, color=colors["mc"], alpha=0.7,
             edgecolor="none", density=True, label="MC simulations")
    ax2.axvline(var_mc, color=colors["mc"],  lw=2, ls="--",
                label=f"MC VaR  ${var_mc:,.0f}")
    ax2.axvline(es_val, color=colors["es"],  lw=2, ls="-",
                label=f"ES (CVaR) ${es_val:,.0f}")

    # Fit and overlay a normal curve for comparison
    mu_mc, sig_mc = mc_losses.mean(), mc_losses.std()
    x_range = np.linspace(mc_losses.min(), mc_losses.max(), 300)
    ax2.plot(x_range, stats.norm.pdf(x_range, mu_mc, sig_mc),
             color=colors["param"], lw=1.5, alpha=0.8, label="Normal fit")

    ax2.set_title(f"Monte Carlo Loss Distribution\n(100k simulations)", color="white", fontsize=12)
    ax2.set_xlabel("Simulated 1-Day Loss ($)", color="#cccccc")
    ax2.set_ylabel("Density", color="#cccccc")
    ax2.xaxis.set_major_formatter(dollar_fmt)
    ax2.tick_params(colors="#aaaaaa")
    leg2 = ax2.legend(framealpha=0.2, labelcolor="white", fontsize=8)
    leg2.get_frame().set_edgecolor("#555555")

    # ── Panel C: VaR comparison bar ────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor("#1a1d27")
    methods = ["Parametric", "Historical", "Monte Carlo", "ES (CVaR)"]
    values  = [var_param, var_hist, var_mc, es_val]
    bar_colors = [colors["param"], colors["hist"], colors["mc"], colors["es"]]
    bars = ax3.bar(methods, values, color=bar_colors, edgecolor="none", alpha=0.85)
    for bar, val in zip(bars, values):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 500,
                 f"${val:,.0f}", ha="center", va="bottom", color="white", fontsize=9)
    ax3.set_title("VaR Method Comparison\n(99% confidence, 1-day)", color="white", fontsize=12)
    ax3.set_ylabel("VaR ($)", color="#cccccc")
    ax3.yaxis.set_major_formatter(dollar_fmt)
    ax3.tick_params(colors="#aaaaaa")

    # ── Panel D: Component VaR — dollar ────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor("#1a1d27")
    bar2 = ax4.bar(tickers, comp_var_dollar, color=colors["bar"], edgecolor="none", alpha=0.85)
    for bar, val in zip(bar2, comp_var_dollar):
        ax4.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 200,
                 f"${val:,.0f}", ha="center", va="bottom", color="white", fontsize=9)
    ax4.set_title("Component VaR by Asset ($)\n(Parametric, 99%)", color="white", fontsize=12)
    ax4.set_ylabel("Component VaR ($)", color="#cccccc")
    ax4.yaxis.set_major_formatter(dollar_fmt)
    ax4.tick_params(colors="#aaaaaa")

    # ── Panel E: Component VaR — % share (pie) ────────────────────────────
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.set_facecolor("#1a1d27")
    wedge_props = dict(width=0.5, edgecolor="#0e1117", linewidth=2)
    wedges, texts, autotexts = ax5.pie(
        comp_pct, labels=tickers, autopct="%1.1f%%",
        colors=colors["bar"], startangle=90,
        wedgeprops=wedge_props, pctdistance=0.75
    )
    for t in texts:      t.set_color("white")
    for t in autotexts:  t.set_color("white"); t.set_fontsize(9)
    ax5.set_title("Component VaR Share (%)\n(Risk contribution per asset)", color="white", fontsize=12)

    plt.suptitle(
        f"Multi-Asset Portfolio VaR Analysis  |  $1M Portfolio  |  99% Confidence  |  1-Day Horizon",
        color="white", fontsize=15, fontweight="bold", y=1.01
    )
    # Save next to this script regardless of working directory
    output_path = Path(__file__).resolve().parent / "portfolio_var.png"
    fig.savefig(output_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.tight_layout()
    plt.show()
    print(f"\nPlot saved → {output_path}")

# ── 7. Print Summary ──────────────────────────────────────────────────────────
def print_summary(var_results, comp_var_dollar, comp_pct, tickers,
                  port_mu, port_vol, portfolio_val, confidence):
    sep = "─" * 54
    print(f"\n{'═'*54}")
    print(f"  PORTFOLIO VAR REPORT  |  99% Confidence, 1-Day")
    print(f"{'═'*54}")
    print(f"  Portfolio Value  : ${portfolio_val:>12,.0f}")
    print(f"  Daily Mean       : {port_mu*100:>+10.4f}%  (${port_mu*portfolio_val:>+,.0f})")
    print(f"  Daily Volatility : {port_vol*100:>10.4f}%  (${port_vol*portfolio_val:>,.0f})")
    print(sep)
    print(f"  {'Method':<20}  {'VaR ($)':>12}  {'VaR (%)':>8}")
    print(sep)
    for method in ["parametric", "historical", "monte_carlo"]:
        val = var_results[method]
        print(f"  {method.capitalize():<20}  ${val:>11,.0f}  {val/portfolio_val*100:>7.3f}%")
    print(sep)
    print(f"  {'Expected Shortfall':<20}  ${var_results['expected_shortfall']:>11,.0f}  "
          f"{var_results['expected_shortfall']/portfolio_val*100:>7.3f}%")
    print(f"\n{'═'*54}")
    print(f"  COMPONENT VAR BREAKDOWN (Parametric)")
    print(f"{'═'*54}")
    print(f"  {'Asset':<8}  {'Weight':>8}  {'Comp VaR ($)':>14}  {'Risk Share':>10}")
    print(sep)
    for i, ticker in enumerate(tickers):
        print(f"  {ticker:<8}  {20:>7}%  ${comp_var_dollar[i]:>13,.0f}  {comp_pct[i]:>9.2f}%")
    print(f"  {'TOTAL':<8}  {'100':>7}%  ${sum(comp_var_dollar):>13,.0f}  {'100.00':>9}%")
    print(f"{'═'*54}\n")

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    returns = fetch_returns(TICKERS, LOOKBACK_DAYS)

    # Compute all three VaR methods
    param_var, port_mu, port_vol = parametric_var(
        returns, WEIGHTS, PORTFOLIO_VAL, CONFIDENCE)

    hist_var, hist_port_returns = historical_var(
        returns, WEIGHTS, PORTFOLIO_VAL, CONFIDENCE)

    mc_var, es_val, mc_port_returns = monte_carlo_var(
        returns, WEIGHTS, PORTFOLIO_VAL, CONFIDENCE, MC_SIMS, HORIZON_DAYS)

    comp_var_dollar, comp_pct, _ = component_var(
        returns, WEIGHTS, PORTFOLIO_VAL, CONFIDENCE)

    var_results = {
        "parametric":         param_var,
        "historical":         hist_var,
        "monte_carlo":        mc_var,
        "expected_shortfall": es_val,
    }

    print_summary(var_results, comp_var_dollar, comp_pct, TICKERS,
                  port_mu, port_vol, PORTFOLIO_VAL, CONFIDENCE)

    plot_results(hist_port_returns, mc_port_returns, var_results, TICKERS,
                 comp_var_dollar, comp_pct, PORTFOLIO_VAL, CONFIDENCE)

if __name__ == "__main__":
    main()
