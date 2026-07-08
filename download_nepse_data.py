"""
NEPSE Historical Price Data Downloader
Source: sharesansar.com (confirmed working endpoints)

Downloads historical close prices for all listed portfolio tickers
to nepse_data/TICKER.csv, and the NEPSE Mutual Fund Sub-Index (id=11)
to nepse_data/NEPSE_MF_INDEX.csv.

Usage:
    python download_nepse_data.py              # all listed tickers from portfolio
    python download_nepse_data.py EBL NMB HBL  # specific tickers only
    python download_nepse_data.py --force       # re-download even if file exists
"""

import sys
import time
import json
import re
from pathlib import Path
from datetime import date, datetime, time as dtime, timedelta, timezone
from urllib.parse import unquote

import requests
import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
BASE_URL      = "https://www.sharesansar.com"
_SCRIPT_DIR   = Path(__file__).resolve().parent
DATA_DIR      = _SCRIPT_DIR / "nepse_data"

MIN_ROWS      = 720    # stop paginating once we have this many rows per ticker (~3 years)
PAGE_SIZE     = 50     # max length the server accepts (menu: 10/20/50)
DELAY_SEC     = 1.0    # pause between requests (be polite)
MF_INDEX_ID   = 11     # NEPSE Mutual Fund sub-index id on sharesansar
MF_DATE_DAYS  = 1150   # calendar-day window for MF index download (~3 yrs of trading days)

CEMF_TICKERS = {"KEF", "C30MF", "MNMF1", "NICGF2", "CSY", "NICFC", "NIBLGF", "NIBSF2"}

HEADERS = {
    "User-Agent":      ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/124.0.0.0 Safari/537.36"),
    "Accept":          "application/json, text/javascript, */*; q=0.01",
    "Accept-Language": "en-US,en;q=0.9",
    "X-Requested-With": "XMLHttpRequest",
}

# ── Staleness helpers ────────────────────────────────────────────────────────
_NEPAL_TZ        = timezone(timedelta(hours=5, minutes=45))
_MARKET_CLOSE    = dtime(15, 0)
# weekday(): Mon=0 Tue=1 Wed=2 Thu=3 Fri=4 Sat=5 Sun=6
# NEPSE trades Sun(6) Mon(0) Tue(1) Wed(2) Thu(3); closed Fri(4) Sat(5)
_TRADING_WEEKDAYS = {0, 1, 2, 3, 6}

def last_complete_trading_day() -> date:
    """Returns the most recent NEPSE trading day whose session has fully closed."""
    now = datetime.now(_NEPAL_TZ)
    # If today's market hasn't closed yet, step back one calendar day
    candidate = now.date() if now.time() >= _MARKET_CLOSE else now.date() - timedelta(days=1)
    # Roll back past any non-trading days (Fri / Sat)
    while candidate.weekday() not in _TRADING_WEEKDAYS:
        candidate -= timedelta(days=1)
    return candidate

def csv_latest_date(path: Path) -> date | None:
    """Returns the latest Date in an existing CSV, or None on any error."""
    try:
        df = pd.read_csv(path, usecols=["Date"], parse_dates=["Date"])
        if df.empty:
            return None
        return df["Date"].max().date()
    except Exception:
        return None

def is_stale(path: Path) -> tuple[bool, date | None]:
    """Returns (needs_update, latest_date_in_file).
    True  → file missing or behind the last complete trading day.
    False → file is already current."""
    if not path.exists():
        return True, None
    latest = csv_latest_date(path)
    if latest is None:
        return True, None
    return latest < last_complete_trading_day(), latest

def merge_and_save(path: Path, new_df: pd.DataFrame) -> None:
    """Appends new rows to an existing CSV, deduplicates on Date, saves sorted."""
    existing = pd.read_csv(path, parse_dates=["Date"])
    combined = pd.concat([existing, new_df], ignore_index=True)
    combined["Date"] = pd.to_datetime(combined["Date"], errors="coerce")
    combined = (combined
                .sort_values("Date")
                .drop_duplicates(subset=["Date"], keep="last")
                .reset_index(drop=True))
    combined.to_csv(path, index=False, date_format="%Y-%m-%d")

def fetch_new_rows(session, xsrf, company_id: int, since_date: date) -> pd.DataFrame:
    """Fetch only rows with Date > since_date. Pages newest-first, stops at first old row."""
    new_rows = []
    start    = 0

    while True:
        total, rows = _price_page(session, xsrf, company_id, start)
        if not rows:
            break
        hit_old = False
        for row in rows:
            d = pd.to_datetime(row.get("published_date", ""), errors="coerce")
            if pd.isna(d):
                continue
            if d.date() > since_date:
                new_rows.append(row)
            else:
                hit_old = True
                break
        if hit_old:
            break
        start += PAGE_SIZE
        if start >= total:
            break
        time.sleep(DELAY_SEC)

    if not new_rows:
        return pd.DataFrame()

    df = pd.DataFrame(new_rows)
    df = df.rename(columns={"published_date": "Date", "close": "Close"})
    df["Date"]  = pd.to_datetime(df["Date"], errors="coerce")
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Date", "Close"]).sort_values("Date").reset_index(drop=True)
    return df[["Date", "Close"]]

def fetch_new_mf_rows(session: requests.Session, xsrf: str, since_date: date) -> pd.DataFrame:
    """Fetch MF sub-index rows from since_date+1 through today."""
    from_date = (since_date + timedelta(days=1)).isoformat()
    to_date   = date.today().isoformat()
    all_rows  = []
    start     = 0

    while True:
        r = session.get(
            BASE_URL + "/index-history-data",
            params={"index_id": MF_INDEX_ID, "from": from_date, "to": to_date,
                    "draw": 1, "start": start, "length": PAGE_SIZE},
            headers={"X-XSRF-TOKEN": xsrf,
                     "Referer": BASE_URL + "/index-history-data"},
            timeout=20,
        )
        r.raise_for_status()
        j     = r.json()
        total = j.get("recordsTotal", 0)
        rows  = j.get("data", [])
        if not rows:
            break
        all_rows.extend(rows)
        start += PAGE_SIZE
        if start >= total:
            break
        time.sleep(DELAY_SEC)

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df = df.rename(columns={"published_date": "Date", "current": "Close"})
    df["Date"]  = pd.to_datetime(df["Date"], errors="coerce")
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Date", "Close"]).sort_values("Date").reset_index(drop=True)
    return df[["Date", "Close"]]

# ── Session & XSRF ───────────────────────────────────────────────────────────
def make_session() -> tuple[requests.Session, str]:
    """Returns (session, xsrf_token).  Visits homepage to initialise cookies."""
    s = requests.Session()
    s.headers.update(HEADERS)
    s.get(BASE_URL + "/", timeout=15)
    xsrf = unquote(s.cookies.get("XSRF-TOKEN", ""))
    return s, xsrf

def refresh_xsrf(session: requests.Session) -> str:
    session.get(BASE_URL + "/", timeout=15)
    return unquote(session.cookies.get("XSRF-TOKEN", ""))

# ── 1. Build symbol → company-id map ─────────────────────────────────────────
def fetch_company_map(session: requests.Session) -> dict[str, int]:
    """Parses the `cmpjson` JS variable embedded in today-share-price."""
    r   = session.get(BASE_URL + "/today-share-price", timeout=15)
    r.raise_for_status()
    m   = re.search(r"var cmpjson\s*=\s*(\[.*?\]);", r.text, re.DOTALL)
    if not m:
        raise RuntimeError(
            "Could not find cmpjson on sharesansar.com. "
            "The site may have changed — open today-share-price in a browser to check."
        )
    companies = json.loads(m.group(1))
    cmap = {c["symbol"].upper(): int(c["id"]) for c in companies if "symbol" in c and "id" in c}
    print(f"  {len(cmap)} companies found on sharesansar\n")
    return cmap

# ── 2. Fetch one page of price history ───────────────────────────────────────
def _price_page(session, xsrf, company_id, start) -> tuple[int, list]:
    r = session.post(
        BASE_URL + "/company-price-history",
        data={"company": company_id, "draw": 1, "start": start, "length": PAGE_SIZE},
        headers={"X-XSRF-TOKEN": xsrf,
                 "Referer": BASE_URL + "/"},
        timeout=20,
    )
    if r.status_code == 419:      # CSRF expired — refresh and retry once
        xsrf = refresh_xsrf(session)
        r = session.post(
            BASE_URL + "/company-price-history",
            data={"company": company_id, "draw": 1, "start": start, "length": PAGE_SIZE},
            headers={"X-XSRF-TOKEN": xsrf,
                     "Referer": BASE_URL + "/"},
            timeout=20,
        )
    r.raise_for_status()
    j     = r.json()
    total = j.get("recordsTotal", 0)
    rows  = j.get("data", [])
    return total, rows

# ── 3. Download price history for one ticker ─────────────────────────────────
def fetch_price_history(session, xsrf, company_id: int) -> pd.DataFrame:
    """Pages through price history newest-first; stops after MIN_ROWS records."""
    all_rows = []
    start    = 0

    # First page — also gives us total record count
    total, rows = _price_page(session, xsrf, company_id, 0)
    all_rows.extend(rows)
    start += PAGE_SIZE

    # Keep fetching until we have enough rows or exhaust the server-side data
    while len(all_rows) < MIN_ROWS and start < total:
        time.sleep(DELAY_SEC)
        _, rows = _price_page(session, xsrf, company_id, start)
        if not rows:
            break
        all_rows.extend(rows)
        start += PAGE_SIZE

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df = df.rename(columns={"published_date": "Date", "close": "Close"})
    df["Date"]  = pd.to_datetime(df["Date"], errors="coerce")
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Date", "Close"]).sort_values("Date").reset_index(drop=True)
    return df[["Date", "Close"]]

# ── 4. Download NEPSE MF Sub-Index ───────────────────────────────────────────
def fetch_mf_index(session: requests.Session, xsrf: str) -> pd.DataFrame:
    """Downloads the NEPSE Mutual Fund Sub-Index from sharesansar (index_id=11)."""
    to_date   = date.today().isoformat()
    from_date = (date.today() - timedelta(days=MF_DATE_DAYS)).isoformat()
    all_rows  = []
    start     = 0

    # First page
    r = session.get(
        BASE_URL + "/index-history-data",
        params={"index_id": MF_INDEX_ID, "from": from_date, "to": to_date,
                "draw": 1, "start": 0, "length": PAGE_SIZE},
        headers={"X-XSRF-TOKEN": xsrf,
                 "Referer": BASE_URL + "/index-history-data"},
        timeout=20,
    )
    r.raise_for_status()
    j     = r.json()
    total = j.get("recordsTotal", 0)
    all_rows.extend(j.get("data", []))
    start += PAGE_SIZE

    while start < total:
        time.sleep(DELAY_SEC)
        r = session.get(
            BASE_URL + "/index-history-data",
            params={"index_id": MF_INDEX_ID, "from": from_date, "to": to_date,
                    "draw": 1, "start": start, "length": PAGE_SIZE},
            headers={"X-XSRF-TOKEN": xsrf,
                     "Referer": BASE_URL + "/index-history-data"},
            timeout=20,
        )
        r.raise_for_status()
        rows = r.json().get("data", [])
        if not rows:
            break
        all_rows.extend(rows)
        start += PAGE_SIZE

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    # Index uses 'current' for the close value
    df = df.rename(columns={"published_date": "Date", "current": "Close"})
    df["Date"]  = pd.to_datetime(df["Date"], errors="coerce")
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Date", "Close"]).sort_values("Date").reset_index(drop=True)
    return df[["Date", "Close"]]

# ── 5. Read portfolio tickers from CSV ───────────────────────────────────────
def read_portfolio_tickers(csv_path: Path = None) -> list[str]:
    """Return sorted list of listed non-CEMF tickers from a portfolio CSV.

    If csv_path is provided, read that file directly.
    Otherwise scan _SCRIPT_DIR for *.csv files (original standalone behaviour).
    """
    if csv_path is None:
        csvs = sorted(
            f for f in _SCRIPT_DIR.glob("*.csv")
            if f.name.upper() != "NEPSE_MF_INDEX.CSV"
        )
        if not csvs:
            return []
        csv_path = csvs[0]
        if len(csvs) > 1:
            print(f"  Multiple CSVs found; reading tickers from: {csv_path.name}")

    raw = pd.read_csv(csv_path, header=None, dtype=str)
    header_row = None
    for i, row in raw.iterrows():
        if any("shares investment" in str(v).lower() for v in row.values):
            header_row = i
            break
    if header_row is None:
        return []

    df = pd.read_csv(csv_path, skiprows=header_row, dtype=str)
    df.columns = [c.strip() for c in df.columns]

    ticker_col = next((c for c in df.columns if "shares investment" in c.lower()), None)
    listed_col = next((c for c in df.columns if c.strip().lower() == "listed ?"), None)
    if not ticker_col:
        return []

    df["_t"] = df[ticker_col].astype(str).str.strip().str.upper()
    if listed_col:
        df["_l"] = df[listed_col].astype(str).str.strip().str.upper()
        df = df[df["_l"] == "YES"]

    tickers = [
        t for t in df["_t"].unique()
        if t and t not in CEMF_TICKERS and len(t) > 1 and t != "NAN"
    ]
    return sorted(tickers)

# ── 6. Download loop ──────────────────────────────────────────────────────────
def download_all(tickers, session, xsrf, cmap, force):
    fresh, updated, downloaded, failed, not_found = [], [], [], [], []

    for i, ticker in enumerate(tickers, 1):
        out    = DATA_DIR / f"{ticker}.csv"
        prefix = f"  [{i:>2}/{len(tickers)}]  {ticker:<10}"

        stale, latest = (True, None) if force else is_stale(out)
        if not stale:
            print(f"{prefix}  ✓ fresh  ({latest})")
            fresh.append(ticker)
            continue

        cid = cmap.get(ticker)
        if cid is None:
            print(f"{prefix}  ✗  not found on sharesansar")
            not_found.append(ticker)
            continue

        try:
            if not force and out.exists() and latest is not None:
                # Incremental: only fetch rows newer than what we have
                df = fetch_new_rows(session, xsrf, cid, latest)
                if df.empty:
                    print(f"{prefix}  ✓ fresh  (no new rows since {latest})")
                    fresh.append(ticker)
                else:
                    merge_and_save(out, df)
                    print(f"{prefix}  ↓ updated  (+{len(df)} rows → {df['Date'].iloc[-1].date()})")
                    updated.append(ticker)
            else:
                # Full download (new file or --force)
                df = fetch_price_history(session, xsrf, cid)
                if df.empty:
                    print(f"{prefix}  ✗  empty response (id={cid})")
                    failed.append(ticker)
                else:
                    df.to_csv(out, index=False, date_format="%Y-%m-%d")
                    span = f"{df['Date'].iloc[0].date()} → {df['Date'].iloc[-1].date()}"
                    print(f"{prefix}  ↓ downloaded  {len(df):>4} rows  ({span})")
                    downloaded.append(ticker)
        except Exception as e:
            print(f"{prefix}  ✗  {e}")
            failed.append(ticker)

        time.sleep(DELAY_SEC)

    return fresh, updated, downloaded, failed, not_found

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args  = [a for a in sys.argv[1:] if a != "--force"]
    force = "--force" in sys.argv

    sep = "═" * 58
    print(f"\n{sep}")
    print("  NEPSE Historical Price Downloader  (sharesansar.com)")
    print(f"{sep}\n")

    DATA_DIR.mkdir(exist_ok=True)

    # Determine tickers
    if args:
        tickers = [t.upper() for t in args]
        print(f"Downloading {len(tickers)} specified ticker(s): {tickers}\n")
    else:
        print("Reading tickers from portfolio CSV …")
        tickers = read_portfolio_tickers()
        if not tickers:
            print("No tickers found. Run with explicit symbols, e.g.:")
            print("  python download_nepse_data.py EBL NMB HBL")
            return
        print(f"  {len(tickers)} non-CEMF listed tickers found\n")

    # Initialise session
    print("Connecting to sharesansar.com …")
    session, xsrf = make_session()
    if not xsrf:
        print("ERROR: Could not obtain XSRF token. Check your internet connection.")
        return
    print(f"  Session ready  (token: {xsrf[:20]}…)\n")

    # Build company map
    print("Fetching company list …")
    try:
        cmap = fetch_company_map(session)
    except Exception as e:
        print(f"ERROR: {e}")
        return

    # Download price histories
    print(f"Checking / updating price history for {len(tickers)} tickers …")
    print(f"  (full downloads: up to {MIN_ROWS} rows per ticker, {PAGE_SIZE} rows/page)\n")
    fresh, updated, downloaded, failed, not_found = download_all(
        tickers, session, xsrf, cmap, force)

    # Download MF sub-index
    mf_path = DATA_DIR / "NEPSE_MF_INDEX.csv"
    mf_stale, mf_latest = (True, None) if force else is_stale(mf_path)
    if not mf_stale:
        print(f"\n  NEPSE_MF_INDEX.csv  ✓ fresh  ({mf_latest})")
    elif not force and mf_path.exists() and mf_latest is not None:
        print(f"\nUpdating NEPSE Mutual Fund Sub-Index (since {mf_latest}) …")
        time.sleep(DELAY_SEC)
        try:
            mf_new = fetch_new_mf_rows(session, xsrf, mf_latest)
            if mf_new.empty:
                print("  ✓ fresh  (no new rows)")
            else:
                merge_and_save(mf_path, mf_new)
                print(f"  ↓ updated  (+{len(mf_new)} rows → "
                      f"{mf_new['Date'].iloc[-1].date()})  → NEPSE_MF_INDEX.csv")
        except Exception as e:
            print(f"  ✗  {e}")
    else:
        print(f"\nFetching NEPSE Mutual Fund Sub-Index (id={MF_INDEX_ID}) …")
        time.sleep(DELAY_SEC)
        try:
            mf_df = fetch_mf_index(session, xsrf)
            if mf_df.empty:
                print("  ✗  No MF index data returned "
                      "(CEMF returns will default to zero in the VaR model)")
            else:
                mf_df.to_csv(mf_path, index=False, date_format="%Y-%m-%d")
                span = (f"{mf_df['Date'].iloc[0].date()} → "
                        f"{mf_df['Date'].iloc[-1].date()}")
                print(f"  ✓  {len(mf_df):>4} rows  ({span})  → NEPSE_MF_INDEX.csv")
        except Exception as e:
            print(f"  ✗  {e}")

    # Summary
    print(f"\n{sep}")
    print(f"  Fresh        : {len(fresh):>3} tickers  (already up to date)")
    print(f"  Updated      : {len(updated):>3} tickers  (incremental rows appended)")
    print(f"  Downloaded   : {len(downloaded):>3} tickers  (full history fetched)")
    print(f"  Not on site  : {len(not_found):>3}")
    if not_found:
        print(f"    → {not_found}")
    print(f"  Errors       : {len(failed):>3}")
    if failed:
        print(f"    → {failed}")
    print(f"  Saved to     : {DATA_DIR}")
    print(f"{sep}\n")

    if not_found:
        print("Tip: tickers marked 'Not on site' may be delisted or use a different")
        print("     symbol on sharesansar.com (e.g. search manually to confirm).\n")

if __name__ == "__main__":
    main()
