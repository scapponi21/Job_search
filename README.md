# JOB_Search

A clean, zero-scraping personal job-tracking pipeline. Job discovery stays in **Gmail + Google Sheets**, while full job descriptions are captured on demand from your normal browser session into a local **DuckDB** database and **Parquet** dataset.

## Architecture

1. **Google Apps Script (`apps_script/Code.gs`)**: Scans Gmail job alerts from LinkedIn and Indeed, strips tracking parameters, deduplicates by `job_key`, and appends triage rows to Google Sheets.
2. **1-Click Browser Extension (`extension/`)**: Minimal Manifest V3 extension (`Alt+Shift+J` or toolbar click) that extracts the job description from the active tab and `POST`s it to the local collector.
3. **Local Python Collector (`collector/`)**: Lightweight FastAPI + DuckDB service on `127.0.0.1:8765` that upserts records into `data/jobs.duckdb` and atomically exports `data/jobs.parquet`.

All three components share the exact same canonical `job_key` contract (`linkedin:<id>`, `indeed:<jk>`, or stripped URL for direct employer portals) so Google Sheets rows join cleanly with `data/jobs.parquet`.

---

## 1. Local Collector Setup

Create and activate a Python virtual environment (`>=3.10`), install dependencies, and start the collector:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

uvicorn collector.main:app --host 127.0.0.1 --port 8765
```

Verify it is running:

```bash
curl http://127.0.0.1:8765/health
```

Environment overrides (optional):
- `JOB_SEARCH_DATA_DIR` (default: `data/`)
- `JOB_SEARCH_HOST` (default: `127.0.0.1`)
- `JOB_SEARCH_PORT` (default: `8765`)

---

## 2. Browser Extension Setup (Chrome / Brave / Edge)

1. Open `chrome://extensions` (or `brave://extensions` / `edge://extensions`).
2. Enable **Developer mode**.
3. Click **Load unpacked** and select the `extension/` directory in this repository.
4. *(Optional)* Pin **JOB_Search Local Clipper** to your toolbar.

> **Firefox note:** In `extension/manifest.json`, replace `"service_worker": "background.js"` under `"background"` with `"scripts": ["background.js"]` to load it as a temporary MV3 add-on via `about:debugging`.

---

## 3. Google Apps Script Setup

1. Open a **fresh Google Sheet tab** (recommended so the 8-column header layout does not collide with any legacy sheet columns).
2. Open **Extensions → Apps Script**.
3. Replace the default code with the contents of `apps_script/Code.gs` and save.
4. Run `processJobEmails` once manually to grant Gmail & Sheets permissions.
5. Run `setupDailyTrigger` once to schedule automatic daily runs at **8:00 AM**.

---

## 4. Daily Triage & Clip Workflow

1. **Triage in Google Sheets:** Review new rows populated from your Gmail alerts and open promising `Job Link` URLs in your normal browser.
2. **1-Click Clip:** On any job page (LinkedIn, Indeed, or a direct employer portal), click the extension icon or press **`Alt+Shift+J`**.
   - **Tip:** If a portal uses an unusual layout, highlight the job description text (> 80 characters) before clipping to use your selection directly.
3. **Badge Status Legend:**
   - `OK` (Green): Job description saved to DuckDB and exported to `data/jobs.parquet`.
   - `EMPTY` (Amber): Extracted text was missing or shorter than 40 characters (aborted).
   - `ERR` (Red): Collector unreachable (is `uvicorn` running on `127.0.0.1:8765`?) or returned an HTTP error.

---

## 5. Joining Google Sheets CSV with `data/jobs.parquet`

Export your Google Sheet tab as CSV (e.g., `data/sheet_triage.csv`) and join it with `data/jobs.parquet` on `job_key`:

```python
import duckdb

df = duckdb.sql("""
    SELECT
        s."Job Key" AS job_key,
        s."Job Title" AS sheet_title,
        j.company,
        j.location,
        j.word_count,
        j.captured_at,
        j.description_text
    FROM read_csv_auto('data/sheet_triage.csv') AS s
    INNER JOIN read_parquet('data/jobs.parquet') AS j
        ON s."Job Key" = j.job_key
    ORDER BY j.captured_at DESC
""").df()

print(df[["job_key", "sheet_title", "company", "word_count"]].head())
```

---

## Running Tests

```bash
source .venv/bin/activate
pytest
```
