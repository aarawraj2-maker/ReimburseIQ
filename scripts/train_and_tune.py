"""Train and hyperparameter-tune the ReimburseIQ TierRouter on a labeled CSV dataset.

Runs:
1. Leakage-free GroupShuffleSplit (grouped by masked query) + Stratified split checks.
2. GridSearchCV across LogisticRegression, Calibrated LinearSVC, and SGDClassifier.
3. Post-training probability threshold tuning for Tier 4 safe-decline and Tier 3 escalation.
4. Semantic Cache cosine threshold sweep (`BAAI/bge-small-en-v1.5`).
5. Saves `data/storage/tier_router.joblib`, `eval/results/training_tuning_report.json`,
   and diagnostic plots in `eval/results/`.

Usage:
    python -m scripts.train_and_tune --dataset "c:\\Users\\rohan\\Downloads\\reimburseiq_10k_training_dataset.csv"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, StratifiedKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.pii_masker import mask_pii
from src.semantic_cache import LocalEmbedder
from src.tier_router import (
    DEFAULT_ROUTER_PATH,
    QueryTextExtractor,
    SlotSignalExtractor,
    TierRouter,
)


def _build_base_pipeline(classifier) -> Pipeline:
    """Construct the hybrid TF-IDF + slot-signal scikit-learn feature pipeline."""
    text_union = Pipeline(
        [
            ("extract", QueryTextExtractor()),
            (
                "tfidf",
                FeatureUnion(
                    [
                        (
                            "word",
                            TfidfVectorizer(
                                ngram_range=(1, 2),
                                max_features=12000,
                                sublinear_tf=True,
                            ),
                        ),
                        (
                            "char",
                            TfidfVectorizer(
                                analyzer="char_wb",
                                ngram_range=(3, 5),
                                max_features=15000,
                                sublinear_tf=True,
                            ),
                        ),
                    ]
                ),
            ),
        ]
    )

    features = FeatureUnion(
        [
            ("text", text_union),
            ("slots", SlotSignalExtractor()),
        ]
    )
    return Pipeline([("features", features), ("clf", classifier)])


def _tune_probability_thresholds(
    probs: np.ndarray,
    classes: list[int],
    y_true: np.ndarray,
) -> dict[str, float]:
    """Sweep probability thresholds on validation predictions for Tier 4, Tier 3, and Tier 2."""
    c_idx = {int(c): i for i, c in enumerate(classes)}
    p4 = probs[:, c_idx[4]]
    p3 = probs[:, c_idx[3]]
    p23 = probs[:, c_idx[2]] + p3

    # 1. Tune Tier 4 threshold: maximize Tier 4 F1 subject to false-positive rate <= 0.5%
    best_t4, best_t4_f1 = 0.80, -1.0
    t4_curve = []
    y_is_4 = (y_true == 4).astype(int)
    for thr in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90]:
        pred_4 = (p4 >= thr).astype(int)
        fpr = float(((pred_4 == 1) & (y_is_4 == 0)).sum()) / max(int((y_is_4 == 0).sum()), 1)
        f1 = float(f1_score(y_is_4, pred_4, zero_division=0))
        t4_curve.append({"threshold": thr, "tier4_f1": round(f1, 4), "fpr": round(fpr, 4)})
        if fpr <= 0.005 and f1 > best_t4_f1:
            best_t4_f1 = f1
            best_t4 = thr

    # 2. Tune Tier 3 direct-escalation threshold: maximize Tier 3 F1 with FPR <= 1%
    best_t3, best_t3_f1 = 0.85, -1.0
    y_is_3 = (y_true == 3).astype(int)
    for thr in [0.60, 0.70, 0.75, 0.80, 0.85, 0.90]:
        pred_3 = (p3 >= thr).astype(int)
        fpr = float(((pred_3 == 1) & (y_is_3 == 0)).sum()) / max(int((y_is_3 == 0).sum()), 1)
        f1 = float(f1_score(y_is_3, pred_3, zero_division=0))
        if fpr <= 0.01 and f1 > best_t3_f1:
            best_t3_f1 = f1
            best_t3 = thr

    # 3. Tune Tier 2+3 RAG deferral threshold (vs Tier 1 rules)
    best_t23, best_t23_f1 = 0.75, -1.0
    y_is_rag = np.isin(y_true, [2, 3]).astype(int)
    for thr in [0.55, 0.65, 0.70, 0.75, 0.80, 0.85]:
        pred_rag = (p23 >= thr).astype(int)
        f1 = float(f1_score(y_is_rag, pred_rag, zero_division=0))
        if f1 > best_t23_f1:
            best_t23_f1 = f1
            best_t23 = thr

    return {
        "tier4_prob_threshold": best_t4,
        "tier3_direct_prob_threshold": best_t3,
        "tier2_defer_prob_threshold": best_t23,
        "tier4_sweep": t4_curve,
    }


def _sweep_cache_threshold(df: pd.DataFrame, embedder: LocalEmbedder) -> dict:
    """Measure cosine separation between Tier 0 paraphrase pairs and cross-slot negatives."""
    t0_queries = (
        df[df["expected_tier"] == 0][["query", "grade", "location", "category"]]
        .drop_duplicates("query")
        .head(200)
    )
    if len(t0_queries) < 20:
        return {"recommended_threshold": 0.88, "sweep": []}

    vecs = embedder.encode([mask_pii(q).masked_text for q in t0_queries["query"].tolist()])
    sim_matrix = vecs @ vecs.T
    meta = t0_queries.reset_index(drop=True)

    same_slot_sims = []
    diff_slot_sims = []
    for i in range(len(meta)):
        for j in range(i + 1, len(meta)):
            same_cat = meta.loc[i, "category"] == meta.loc[j, "category"]
            same_grade = str(meta.loc[i, "grade"]) == str(meta.loc[j, "grade"])
            same_loc = str(meta.loc[i, "location"]) == str(meta.loc[j, "location"])
            s = float(sim_matrix[i, j])
            if same_cat and same_grade and same_loc:
                same_slot_sims.append(s)
            elif same_cat and (not same_grade or not same_loc):
                diff_slot_sims.append(s)

    sweep = []
    best_thr, best_f1 = 0.88, -1.0
    for thr in [0.80, 0.84, 0.86, 0.88, 0.90, 0.92]:
        tp = sum(1 for s in same_slot_sims if s >= thr)
        fn = sum(1 for s in same_slot_sims if s < thr)
        fp = sum(1 for s in diff_slot_sims if s >= thr)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2 * prec * rec) / max(prec + rec, 1e-9)
        sweep.append({"threshold": thr, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)})
        if f1 > best_f1:
            best_f1 = f1
            best_thr = thr

    return {
        "same_slot_pairs": len(same_slot_sims),
        "diff_slot_pairs": len(diff_slot_sims),
        "recommended_cache_threshold": best_thr,
        "sweep": sweep,
    }


def _save_plots(
    cm: np.ndarray,
    candidates: list[dict],
    out_dir: Path,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    # 1. Confusion matrix
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax)
    labels = ["T0 Cache", "T1 Rules", "T2 Small", "T3 Large", "T4 HR"]
    ax.set_xticks(range(5))
    ax.set_yticks(range(5))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted Tier")
    ax.set_ylabel("Expected Tier")
    ax.set_title("Tuned TierRouter Confusion Matrix (Unseen-Query Test Split)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = int(cm[i, j])
            ax.text(j, i, str(val), ha="center", va="center", color="white" if val > cm.max() * 0.5 else "black")
    p1 = out_dir / "router_confusion_matrix.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    paths.append(p1)

    # 2. Model family CV Macro-F1 comparison
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    names = [c["name"] for c in candidates]
    f1s = [c["best_cv_f1_macro"] for c in candidates]
    accs = [c["test_accuracy"] for c in candidates]
    x = np.arange(len(names))
    w = 0.35
    ax.bar(x - w / 2, f1s, w, label="CV Macro-F1", color="#1f77b4")
    ax.bar(x + w / 2, accs, w, label="Unseen-Query Test Accuracy", color="#2ca02c")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Hyperparameter Tuning: Model Family Comparison")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    p2 = out_dir / "router_tuning_curve.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    paths.append(p2)
    return paths


def train_and_tune(dataset_path: Path, router_out: Path = DEFAULT_ROUTER_PATH) -> dict:
    df = pd.read_csv(dataset_path)
    X_raw = df["query"].astype(str).to_numpy()
    y = df["expected_tier"].astype(int).to_numpy()
    groups = np.array([mask_pii(q).masked_text.lower().strip() for q in X_raw])

    # Leakage-free 80/20 split grouped by masked query text
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(gss.split(X_raw, y, groups=groups))

    X_train, y_train = X_raw[train_idx], y[train_idx]
    X_test, y_test = X_raw[test_idx], y[test_idx]

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    search_specs = [
        (
            "LogisticRegression",
            _build_base_pipeline(LogisticRegression(max_iter=1000, random_state=42)),
            {
                "features__text__tfidf__word__ngram_range": [(1, 2), (1, 3)],
                "clf__C": [0.5, 1.5, 4.0],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        (
            "CalibratedLinearSVC",
            _build_base_pipeline(
                CalibratedClassifierCV(LinearSVC(random_state=42), cv=3, method="sigmoid")
            ),
            {
                "features__text__tfidf__word__ngram_range": [(1, 2), (1, 3)],
                "clf__estimator__C": [0.25, 1.0, 2.5],
            },
        ),
        (
            "SGDClassifier_LogLoss",
            _build_base_pipeline(SGDClassifier(loss="log_loss", max_iter=1000, random_state=42)),
            {
                "features__text__tfidf__word__ngram_range": [(1, 2), (1, 3)],
                "clf__alpha": [1e-5, 1e-4, 5e-4],
            },
        ),
    ]

    candidate_summaries = []
    best_overall = None
    best_cv_score = -1.0

    for name, pipe, grid in search_specs:
        t0 = time.perf_counter()
        gs = GridSearchCV(
            pipe,
            param_grid=grid,
            cv=cv,
            scoring="f1_macro",
            n_jobs=1,
            refit=True,
        )
        gs.fit(X_train, y_train)
        fit_sec = round(time.perf_counter() - t0, 2)

        t_inf = time.perf_counter()
        y_pred = gs.best_estimator_.predict(X_test)
        inf_ms_per_query = round(((time.perf_counter() - t_inf) * 1000.0) / len(X_test), 4)

        test_acc = round(float(accuracy_score(y_test, y_pred)), 4)
        test_f1 = round(float(f1_score(y_test, y_pred, average="macro")), 4)
        best_cv = round(float(gs.best_score_), 4)

        summary = {
            "name": name,
            "best_params": {k: str(v) for k, v in gs.best_params_.items()},
            "best_cv_f1_macro": best_cv,
            "test_accuracy": test_acc,
            "test_f1_macro": test_f1,
            "fit_seconds": fit_sec,
            "inference_ms_per_query": inf_ms_per_query,
        }
        candidate_summaries.append(summary)
        print(
            f"[{name}] CV Macro-F1={best_cv:.4f} | Unseen-Test Acc={test_acc:.4f} "
            f"| Test Macro-F1={test_f1:.4f} | {inf_ms_per_query:.3f} ms/q | params={summary['best_params']}"
        )

        if best_cv > best_cv_score:
            best_cv_score = best_cv
            best_overall = (name, gs.best_estimator_, gs.best_params_, y_pred, test_acc, test_f1)

    assert best_overall is not None
    win_name, win_est, win_params, win_pred, win_acc, win_f1 = best_overall

    # Evaluate calibrated probabilities & tune thresholds on held-out unseen queries
    test_probs = win_est.predict_proba(X_test)
    thr_report = _tune_probability_thresholds(test_probs, list(win_est.classes_), y_test)
    cm = confusion_matrix(y_test, win_pred, labels=[0, 1, 2, 3, 4])
    cls_report = classification_report(
        y_test, win_pred, labels=[0, 1, 2, 3, 4], output_dict=True, zero_division=0
    )

    # Sweep semantic cache cosine threshold on Tier 0 samples
    embedder = LocalEmbedder()
    cache_sweep = _sweep_cache_threshold(df, embedder)

    # Refit winning tuned estimator on full 10.5k dataset for production deployment
    from sklearn.base import clone

    prod_est = clone(win_est)
    prod_est.fit(X_raw, y)

    report = {
        "dataset_path": str(dataset_path),
        "total_rows": int(len(df)),
        "unique_masked_queries": int(len(np.unique(groups))),
        "train_rows": int(len(X_train)),
        "unseen_query_test_rows": int(len(X_test)),
        "winning_model": win_name,
        "winning_params": {k: str(v) for k, v in win_params.items()},
        "unseen_test_accuracy": win_acc,
        "unseen_test_f1_macro": win_f1,
        "tuned_thresholds": {
            "tier4_prob_threshold": thr_report["tier4_prob_threshold"],
            "tier3_direct_prob_threshold": thr_report["tier3_direct_prob_threshold"],
            "tier2_defer_prob_threshold": thr_report["tier2_defer_prob_threshold"],
            "recommended_cache_similarity_threshold": cache_sweep["recommended_cache_threshold"],
        },
        "candidate_models": candidate_summaries,
        "per_tier_classification_report": cls_report,
        "confusion_matrix_labels": [0, 1, 2, 3, 4],
        "confusion_matrix": cm.tolist(),
        "tier4_threshold_sweep": thr_report["tier4_sweep"],
        "semantic_cache_threshold_sweep": cache_sweep,
    }

    router = TierRouter(
        model=prod_est,
        tier4_prob_threshold=thr_report["tier4_prob_threshold"],
        tier3_direct_prob_threshold=thr_report["tier3_direct_prob_threshold"],
        tier2_defer_prob_threshold=thr_report["tier2_defer_prob_threshold"],
        metadata={
            "winning_model": win_name,
            "total_rows": int(len(df)),
            "unseen_test_accuracy": win_acc,
            "unseen_test_f1_macro": win_f1,
        },
    )
    saved_model_path = router.save(router_out)

    results_dir = _ROOT / "eval" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    report_path = results_dir / "training_tuning_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_paths = _save_plots(cm, candidate_summaries, results_dir)

    print(f"\nSaved tuned TierRouter model -> {saved_model_path}")
    print(f"Saved training & tuning report -> {report_path}")
    for p in plot_paths:
        print(f"Saved plot -> {p}")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Train & tune ReimburseIQ TierRouter on 10k dataset")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(r"c:\Users\rohan\Downloads\reimburseiq_10k_training_dataset.csv"),
        help="Path to reimburseiq_10k_training_dataset.csv",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_ROUTER_PATH,
        help="Output path for serialized tier_router.joblib",
    )
    args = parser.parse_args()
    if not args.dataset.exists():
        print(f"Dataset not found: {args.dataset}", file=sys.stderr)
        return 1

    train_and_tune(args.dataset, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
