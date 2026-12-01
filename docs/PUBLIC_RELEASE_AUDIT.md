# Current public repository audit and safe cleanup

**Baseline inspected:** `Fadeyboi/customer-retention-intelligence`, `main`, commit `2451a260f856ba52dc90d3603a4da01fdf9d6cea` (1 December 2026). This patch contains reviewed changes, **not a mutation of GitHub**. Run the checks against your local clone before pushing; the branch may have changed since the audit.

## Confirmed current-tree problems at the baseline

| Path | Finding | Required action |
|---|---|---|
| `data/raw/online+retail+ii.zip` | Original dataset archived in Git (~45 MB) | Untrack; user can download from UCI |
| `data/raw/online_retail_II.xlsx` | Original Excel workbook in Git (~45 MB) | Untrack; preserve local copy |
| `data/interim/retail_combined_raw.parquet` | Generated interim transaction table (~7 MB) | Untrack; regenerate locally |
| `reports/milestone4/churn_model.joblib` | Saved Python estimator (~23 MB) | Untrack; regenerate locally; never load unknown model files |
| `src/retention/__pycache__/` | Tracked `.pyc` bytecode | Untrack; Python regenerates it |
| `ADD_TO_GITIGNORE.txt` / `APPLY_PATCH.md` | Obsolete temporary patch instructions | Untrack; keep locally if desired |
| `.gitignore` | Two Git shell commands mistakenly pasted as ignore patterns | Replace with patch version |

**Confirmed improvements:** The current branch no longer tracks `reports/milestone4/test_predictions.csv`, any files under `reports/milestone5/`, or `.idea/`. The `.devcontainer` no longer disables CORS/XSRF. Preserve these improvements.

The public demo intentionally *does* track reviewed aggregates and fictional records under `dashboard/demo_data/`, including `customer_rfm.csv`; do **not** untrack that folder. The new 225-row synthetic RFM export replaces the inconsistent previous export and is validated against the real analytics function.

## Safe PowerShell commands — no local data deletion

Run from the project root, ideally on a clean working tree. Take a backup of important uncommitted work before editing. First check:

```powershell
git status --short
git branch --show-current
git ls-files data/raw data/interim src/retention/__pycache__ reports/milestone4/churn_model.joblib
```

After extracting the patch, use **`--cached` to remove files only from Git's index, preserving the working-tree files on your disk**:

```powershell
git rm -r --cached --ignore-unmatch -- data/raw data/interim src/retention/__pycache__
git rm --cached --ignore-unmatch -- reports/milestone4/churn_model.joblib
git rm --cached --ignore-unmatch -- ADD_TO_GITIGNORE.txt APPLY_PATCH.md
```

Stage exactly the reviewed replacement files and regression tests:

```powershell
git add .gitignore README.md docs/DEPLOY_GITHUB.md docs/PUBLIC_RELEASE_AUDIT.md
git add dashboard/demo_data/customer_rfm.csv scripts/generate_demo_rfm.py tests/test_demo_rfm_integrity.py
```

Now **inspect before committing**:

```powershell
git diff --cached --name-status
git diff --cached --check
git status --short
python scripts/audit_public_tree.py
python scripts/generate_demo_rfm.py --check
python -m pytest tests/ -v
```

The audit script is read-only. It should no longer flag these paths once staged for removal. Confirm your originals still exist locally with `Test-Path data/raw/online_retail_II.xlsx` and `Test-Path reports/milestone4/churn_model.joblib`. If you see any unexpected deletion or staging, **do not commit**. To undo a staged removal without deleting your local file: `git restore --staged -- <path>`.

Only after reviewing the diff:

```powershell
git commit -m "Validate synthetic RFM demo and clean public research artifacts"
git push origin main
```

The later Streamlit Cloud rebuild will use this new commit. Cloud demo mode does not use your local raw files or model binary.

## History is separate from the current Git tree

The earlier real customer-level exports were verified in a previous Git commit even though the present `main` tree no longer contains them. **`git rm --cached` does not erase that historical exposure**, nor does it shrink old Git history. Historical files may remain accessible via commit URLs, clones or archives. Rewriting history is a separate, potentially disruptive operation; don't do it without backups and understanding its effects on the deployed app and collaborators.

Official GitHub references:
- https://docs.github.com/en/get-started/git-basics/ignoring-files
- https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github
- https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/removing-sensitive-data-from-a-repository

A complete security review must also check current and past commits for passwords, keys or tokens and review GitHub's security alerts. The scan above covers current **tracked paths**, not every historical blob or dependency vulnerability.

## Release acceptance criteria

- All **225 synthetic RFM rows** have mathematically consistent dates, recency, frequency, monetary value, percentile scores and segment labels.
- All five RFM segments are represented. Synthetic scatter distributions are not portrayed as the 5,850-customer historical distribution.
- `python scripts/generate_demo_rfm.py --check` and all repository tests pass.
- Current Git tree excludes raw/interim data, tracked cache bytecode, model files and per-customer prediction exports.
- `.gitignore` is syntactically correct and public demo CSVs remain tracked.
- Cloud uses Python 3.11, `dashboard/app.py`, the lightweight dashboard requirements and `demo` mode.
- Browser smoke test covers all nine pages; historical findings and synthetic examples remain clearly differentiated.
