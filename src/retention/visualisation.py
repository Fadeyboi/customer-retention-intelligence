
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def save_visualisations(
    monthly: pd.DataFrame,
    rfm: pd.DataFrame,
    segments: pd.DataFrame,
    cohorts: pd.DataFrame,
    output_dir: Path,
):
    """Generate and save milestone 3 figures."""

    output_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    # --------------------------------------------------
    # 1. Monthly sales
    # --------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 5))

    month_dates = pd.to_datetime(
        monthly["month"] + "-01"
    )

    ax.plot(
        month_dates,
        monthly["gross_purchase_value"] / 1_000_000,
        marker="o",
        linewidth=2,
    )

    ax.set_title("Monthly Gross Purchase Value")
    ax.set_xlabel("Month")
    ax.set_ylabel("Gross Purchase Value (£ millions)")

    fig.autofmt_xdate()
    fig.tight_layout()

    fig.savefig(
        output_dir / "monthly_sales.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    # --------------------------------------------------
    # 2. Customer segments
    # --------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(
        segments["segment"],
        segments["customers"],
    )

    ax.set_title("Customers by RFM Segment")
    ax.set_xlabel("Customer Segment")
    ax.set_ylabel("Number of Customers")

    ax.tick_params(axis="x", rotation=20)

    fig.tight_layout()

    fig.savefig(
        output_dir / "rfm_segments.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    # --------------------------------------------------
    # 3. Recency versus monetary value
    # --------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6))

    ax.scatter(
        rfm["recency_days"],
        rfm["monetary_value"],
        alpha=0.35,
        s=18,
    )

    ax.set_yscale("log")

    ax.set_title(
        "Customer Recency vs Monetary Value"
    )
    ax.set_xlabel("Days Since Last Purchase")
    ax.set_ylabel("Gross Purchase Value (£, log scale)")

    fig.tight_layout()

    fig.savefig(
        output_dir / "rfm_scatter.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    # --------------------------------------------------
    # 4. Cohort retention heatmap
    # --------------------------------------------------
    retention_matrix = cohorts.pivot(
        index="cohort_month",
        columns="cohort_age_months",
        values="retention_rate_pct",
    )

    # Month 0 through month 11.
    retention_matrix = retention_matrix.reindex(
        columns=range(12)
    )

    fig, ax = plt.subplots(figsize=(14, 10))

    sns.heatmap(
        retention_matrix,
        annot=True,
        fmt=".0f",
        cmap="Blues",
        vmin=0,
        vmax=100,
        mask=retention_matrix.isna(),
        linewidths=0.3,
        cbar_kws={
            "label": "Active Customers (%)"
        },
        ax=ax,
    )

    ax.set_title(
        "Monthly Customer Cohort Retention"
    )
    ax.set_xlabel(
        "Months Since First Observed Purchase"
    )
    ax.set_ylabel("First Observed Purchase Month")

    fig.tight_layout()

    fig.savefig(
        output_dir / "cohort_retention.png",
        dpi=180,
        bbox_inches="tight",
    )
    plt.close(fig)

    print(f"\nVisualisations saved to: {output_dir}")
