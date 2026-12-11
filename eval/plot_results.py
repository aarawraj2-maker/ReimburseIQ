"""Generate matplotlib comparison charts from benchmark and ablation CSVs.

Usage:
    python -m eval.plot_results
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def generate_plots(results_dir: Path | None = None) -> list[Path]:
    res_dir = results_dir or (_ROOT / "eval" / "results")
    bench_csv = res_dir / "benchmark_results.csv"
    ablation_csv = res_dir / "ablation_results.csv"
    generated: list[Path] = []

    if bench_csv.exists():
        df = pd.read_csv(bench_csv)

        # 1. Cumulative Cost Comparison (Optimized vs Naive)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        x = range(1, len(df) + 1)
        ax.plot(x, df["naive_cost_inr"].cumsum(), label="Naive Baseline (INR)", color="#d62728", linewidth=2.2)
        ax.plot(x, df["opt_cost_inr"].cumsum(), label="ReimburseIQ 5-Tier (INR)", color="#2ca02c", linewidth=2.2)
        ax.set_title("Cumulative Shadow Compute Cost: ReimburseIQ vs Naive Baseline")
        ax.set_xlabel("Query # (50-Query Benchmark)")
        ax.set_ylabel("Cumulative Cost (INR)")
        ax.grid(alpha=0.3)
        ax.legend()
        p1 = res_dir / "cost_comparison.png"
        fig.tight_layout()
        fig.savefig(p1, dpi=150)
        plt.close(fig)
        generated.append(p1)

        # 2. Tier Distribution Bar Chart
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        counts = df["actual_tier"].value_counts().sort_index()
        labels = [f"Tier {t}" for t in counts.index]
        ax.bar(labels, counts.values, color=["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#7f7f7f"][: len(counts)])
        ax.set_title("Query Resolution Across the 5-Tier Cascade")
        ax.set_ylabel("Number of Queries")
        ax.grid(axis="y", alpha=0.3)
        p2 = res_dir / "tier_distribution.png"
        fig.tight_layout()
        fig.savefig(p2, dpi=150)
        plt.close(fig)
        generated.append(p2)

    if ablation_csv.exists():
        adf = pd.read_csv(ablation_csv)
        fig, ax = plt.subplots(figsize=(8.5, 4.5))
        ax.barh(adf["variant"], adf["total_cost_inr"], color="#4c78a8")
        ax.set_title("Ablation Study: Total 50-Query Spend by Variant (INR)")
        ax.set_xlabel("Total Cost (INR)")
        ax.grid(axis="x", alpha=0.3)
        p3 = res_dir / "ablation_savings.png"
        fig.tight_layout()
        fig.savefig(p3, dpi=150)
        plt.close(fig)
        generated.append(p3)

    return generated


def main() -> int:
    paths = generate_plots()
    if not paths:
        print("No result CSVs found in eval/results/. Run eval.run_benchmark or eval.run_ablation first.")
        return 1
    for p in paths:
        print(f"Saved chart: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
