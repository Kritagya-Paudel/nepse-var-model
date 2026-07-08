"""
Adapter: convert 'My Shares Values.csv' (Scrip / Value-as-of-LTP layout)
into the standard NEPSE-export layout the VaR model expects
(columns containing 'Shares Investment', 'Current Valuation', 'listed', 'Sector').

Writes 'My Shares Values_adapted.csv' next to this script.
"""
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC  = HERE / "My Shares Values.csv"
OUT  = HERE / "My Shares Values_adapted.csv"

# Known closed-end mutual funds in this holding -> route through MF index proxy.
CEMF = {"SFMF"}

def clean(v):
    s = str(v).replace(",", "").replace('"', "").strip()
    try:
        return float(s)
    except ValueError:
        return None

df = pd.read_csv(SRC, dtype=str)
df.columns = [c.strip() for c in df.columns]

rows = []
for _, r in df.iterrows():
    scrip = str(r.get("Scrip", "")).strip().upper()
    val   = clean(r.get("Value as of LTP"))
    bal   = clean(r.get("Current Balance"))
    if not scrip or scrip in ("", "NAN") or "TOTAL" in scrip or val is None or val <= 0:
        continue
    sector = ("12  CLOSE ENDED MUTUAL FUND SCHEME" if scrip in CEMF
              else "01  EQUITY")
    rows.append({
        "S.No": len(rows) + 1,
        "Shares Investment": scrip,
        "Balance kitta": f"{bal:.2f}" if bal is not None else "0",
        "Current Valuation": f"{val:.2f}",
        "listed ?": "YES",
        "Sector": "Stocks or Equity 01",
        "Sub Sector": sector,
    })

out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
print(f"Wrote {OUT} with {len(out)} positions, total = {sum(clean(x) for x in out['Current Valuation']):,.2f}")
