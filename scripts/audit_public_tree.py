"""Read-only pre-publication audit of tracked Git paths.

No network access, no file mutations, no credential contents printed.
Execute from the Git repository root using Python 3.11.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def tracked_paths():
    result = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT,
                            check=True, stdout=subprocess.PIPE)
    return [part.decode("utf-8", errors="replace") for part in result.stdout.split(b"\x00") if part]


def classify(path: str) -> str | None:
    p = path.replace("\\", "/")
    lower = p.lower()
    if lower.startswith(".idea/"):
        return "Review: tracked IDE settings"
    if lower.startswith("reports/milestone5/"):
        return "Private historical ML output; untrack before publishing"
    if lower == "reports/milestone4/test_predictions.csv":
        return "Private customer-level prediction export; untrack"
    if lower.startswith(("data/raw/", "data/interim/", "data/processed/")) and not lower.endswith(".gitkeep"):
        return "Private transaction or customer-level data; untrack"
    if lower.endswith((".joblib", ".pkl", ".parquet", ".xlsx", ".xls")):
        return "Review: raw data or binary model artifact"
    if lower.endswith((".env", "secrets.toml", ".pem", ".key", ".p12")):
        return "Potential secret/credential file; urgent review"
    if lower == "add_to_gitignore.txt":
        return "Obsolete temporary patch instruction file"
    return None


def main() -> int:
    try:
        paths = tracked_paths()
    except (OSError, subprocess.CalledProcessError) as exc:
        print(f"Could not run git ls-files: {exc}")
        return 2
    findings = [(p, classify(p)) for p in paths if classify(p)]
    print(f"Tracked Git entries: {len(paths):,}")
    if findings:
        for path, issue in findings:
            print(f"CHECK: {path} — {issue}")
        print(f"{len(findings)} path(s) require human review. No changes made.")
        return 1
    print("No known sensitive filename patterns detected in the current Git index.")
    print("This does NOT scan file contents, remote branches, credentials or Git history.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
