# Deploy Retail Customer Intelligence safely

## Quick configuration

| Setting | Required value |
|---|---|
| Repository | `Fadeyboi/customer-retention-intelligence` |
| Branch | `main` |
| Streamlit entrypoint | `dashboard/app.py` |
| Dependencies | `dashboard/requirements.txt` (next to app.py) |
| Python | **3.11** (select in Advanced settings) |
| `RETENTION_DATA_MODE` | `demo` (set explicitly, or rely on safe default) |

The hosted app uses only tracked `dashboard/demo_data/` aggregate and fictional customer examples. **Do not upload real per-customer exports, PostgreSQL credentials, raw workbooks or serialized model binaries.**

## Pre-deployment release checks

1. Read [`PUBLIC_RELEASE_AUDIT.md`](PUBLIC_RELEASE_AUDIT.md). Untrack already-committed raw data, interim parquet, Python caches and saved model artifacts using **`git rm --cached`**, keeping them on local disk.
2. In your full local research environment, run:

   ```powershell
   $env:PYTHONPATH = "src"
   python scripts/generate_demo_rfm.py --check
   python -m pytest tests/ -v
   python scripts/audit_public_tree.py
   ```

3. For the hosted demo only:

   ```powershell
   python -m pip install -r dashboard/requirements.txt
   $env:RETENTION_DATA_MODE = "demo"
   python -m streamlit run dashboard/app.py
   ```

4. Check all nine pages, paying particular attention to the **RFM synthetic scatter** and the difference between aggregate statistics and fictional example rows. All 225 synthetic profiles must pass the RFM integrity tests.
5. Confirm `git status --short` and `git diff --cached --name-status` contain only the intended release files. Never stage with `git add .` until you understand the entire working tree.

## Streamlit Community Cloud

1. Commit/push the reviewed changes to your GitHub repository.
2. Open https://share.streamlit.io/ and configure the `main` branch and `dashboard/app.py` entrypoint.
3. Select Python **3.11** under Advanced settings. Your previous PyArrow build failure occurred under Python 3.14 and an incompatible binary/build configuration.
4. Set `RETENTION_DATA_MODE=demo` if you define environment variables for the app. Don't add database secrets: demo mode doesn't need them.
5. Confirm the application title is **Retail Customer Intelligence**, and every detailed customer view explicitly identifies fictional rows.
6. Add the tested app URL to the GitHub About section and README only after verifying the deployed app actually works.

See Streamlit's current guidance:
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies
- https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app/upgrade-python

## What the public demo includes

- **Real aggregated** sales, invoice counts, RFM segment totals, cohort retention and model performance summaries.
- **Fictional** `DEMO-` customer IDs and deterministic profile examples. Their dates, RFM ranks and segment classifications are consistent with the real analytics function, but their distribution is not representative of all 5,850 historical customers.
- **No live model serving.** Saved estimators, original customer-level predictions and PostgreSQL data remain local.

## Troubleshooting

- **Dashboard won't install:** verify Python 3.11 and the lightweight dashboard requirements rather than the full research environment.
- **RFM data validation fails:** run `python scripts/generate_demo_rfm.py --check`. If the tracked synthetic CSV is outdated, review `--write` before committing the regenerated data.
- **Missing public CSVs:** ensure `dashboard/demo_data/` is tracked. `.gitignore` must not exclude these reviewed demo assets.
- **Missing local private data:** local mode expects genuine outputs and is intentionally not supported on the public deployment.
- **Streamlit heading icon error:** existing dashboard pages use Material Symbols via Markdown, avoiding unsupported `icon=` parameters on older heading methods.
- **Git history exposure:** removing files from the current branch does not remove them from prior commits. See the audit and GitHub history-removal documentation.
