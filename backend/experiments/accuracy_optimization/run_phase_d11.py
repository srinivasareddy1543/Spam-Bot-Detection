"""
PHASE D.11 — COMPLETE PIPELINE ORCHESTRATOR
Runs all 8 steps in sequence, generates all deliverables,
computes anti-overfitting report, and prints PASS/FAIL.

Requirements:
- Uses existing validated dataset and schema
- Does NOT modify calibration layer
- Does NOT modify raw model outputs
- Does NOT alter whitelist logic
- Preserves all D.10 calibration protections
- All outputs written to: backend/experiments/accuracy_optimization/
"""

import os
import sys
import json
import time
import shutil
import numpy as np
import pandas as pd

# Ensure backend is on the path
# __file__ = backend/experiments/accuracy_optimization/run_phase_d11.py
# BACKEND_DIR = backend/
BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, BACKEND_DIR)
# REPO_ROOT = parent of backend/
REPO_ROOT = os.path.abspath(os.path.join(BACKEND_DIR, ".."))
os.chdir(REPO_ROOT)  # Repo root so relative paths like backend/... work

OUT_DIR = os.path.join("backend", "experiments", "accuracy_optimization")
DATA_PATH = os.path.join("backend", "datasets", "features", "master_feature_matrix.parquet")
BENCHMARK_PATH = os.path.join("backend", "experiments", "real_world_validation", "benchmark_dataset.csv")

# ============================================================
# SUCCESS CRITERIA (Phase D.11)
# ============================================================
TARGET_ACCURACY = 0.95
TARGET_F1 = 0.90
TARGET_FPR = 0.05
STRETCH_ACCURACY = 0.98
STRETCH_F1 = 0.95
STRETCH_FPR = 0.02
OVERFITTING_THRESHOLD = 0.05  # 5%


def run_step(step_num, name, fn, *args, **kwargs):
    print()
    print(f"{'='*60}")
    print(f"STEP {step_num}: {name}")
    print(f"{'='*60}")
    t0 = time.time()
    result = fn(*args, **kwargs)
    elapsed = time.time() - t0
    print(f"[DONE] Step {step_num} completed in {elapsed:.1f}s")
    return result


def compute_per_platform_metrics(df, y_true, y_pred, y_proba):
    """Compute separate metrics for Twitter, Instagram, Combined."""
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                  f1_score, roc_auc_score, confusion_matrix)

    def platform_metrics(mask, label):
        if mask.sum() == 0:
            return {"samples": 0, "note": "no samples for this platform"}
        yt = y_true[mask]
        yp = y_pred[mask]
        yprob = y_proba[mask] if y_proba is not None else None

        acc = float(accuracy_score(yt, yp))
        prec = float(precision_score(yt, yp, average="macro", zero_division=0))
        rec = float(recall_score(yt, yp, average="macro", zero_division=0))
        f1 = float(f1_score(yt, yp, average="macro", zero_division=0))

        # Binary for FPR/FNR
        yt_bin = (yt != 0).astype(int)
        yp_bin = (yp != 0).astype(int)
        cm = confusion_matrix(yt_bin, yp_bin, labels=[0, 1])
        fpr, fnr = 0.0, 0.0
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0

        auc = None
        if yprob is not None:
            try:
                auc = float(roc_auc_score(yt_bin, 1.0 - yprob[:, 0]))
            except Exception:
                pass

        return {
            "platform": label,
            "samples": int(mask.sum()),
            "accuracy": round(acc, 6),
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "roc_auc": round(auc, 6) if auc else None,
            "fpr": round(fpr, 6),
            "fnr": round(fnr, 6),
        }

    # Determine platform from account_type or platform column
    if "platform" in df.columns:
        tw_mask = (df["platform"] == "twitter").values
        ig_mask = (df["platform"] == "instagram").values
    else:
        # Infer from account types (twitter bot types vs instagram types)
        ig_types = {"instagram_bot", "ig_bot", "ig_fake", "instagram_fake"}
        tw_mask = np.array([str(t).lower() not in ig_types for t in df["account_type"].values])
        ig_mask = ~tw_mask

    combined_mask = np.ones(len(y_true), dtype=bool)

    return {
        "twitter": platform_metrics(tw_mask, "Twitter"),
        "instagram": platform_metrics(ig_mask, "Instagram"),
        "combined": platform_metrics(combined_mask, "Combined"),
    }


def generate_real_world_benchmark(out_dir, model, feature_cols, df_test, y_test, y_proba):
    """Step 8: Run real-world benchmark, generate all required files."""
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                  f1_score, roc_auc_score, confusion_matrix,
                                  roc_curve, precision_recall_curve)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print("  Generating real-world benchmark outputs...")

    y_pred_raw = model.predict(df_test[feature_cols].fillna(0))
    # CatBoost may return 2D array for multi-class; flatten to 1D list of ints
    y_pred = np.array(y_pred_raw).flatten().astype(int)
    y_proba_arr = model.predict_proba(df_test[feature_cols].fillna(0))

    # === real_world_results.csv ===
    results_rows = []
    for i in range(len(df_test)):
        row = {
            "user_id": df_test.index[i],
            "true_label": int(y_test.iloc[i]),
            "predicted_label": int(y_pred[i]),
            "bot_probability": round(float(1.0 - y_proba_arr[i, 0]), 6),
            "genuine_probability": round(float(y_proba_arr[i, 0]), 6),
        }
        results_rows.append(row)
    results_df = pd.DataFrame(results_rows)
    csv_path = os.path.join(out_dir, "real_world_results.csv")
    results_df.to_csv(csv_path, index=False)
    print(f"  [OK] {csv_path}")

    # === real_world_predictions.json ===
    predictions = [
        {
            "index": i,
            "true_label": int(y_test.iloc[i]),
            "predicted_label": int(y_pred[i]),
            "probabilities": {f"class_{j}": round(float(y_proba_arr[i, j]), 6)
                               for j in range(y_proba_arr.shape[1])}
        }
        for i in range(len(y_pred))
    ]
    pred_path = os.path.join(out_dir, "real_world_predictions.json")
    with open(pred_path, "w", encoding="utf-8") as fp:
        json.dump(predictions, fp, indent=2)
    print(f"  [OK] {pred_path}")

    # Overall metrics
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    y_test_bin = (y_test != 0).astype(int).values
    y_pred_bin = (y_pred != 0).astype(int)
    bot_proba = 1.0 - y_proba_arr[:, 0]

    cm = confusion_matrix(y_test_bin, y_pred_bin, labels=[0, 1])
    fpr_val, fnr_val = 0.0, 0.0
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        fpr_val = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr_val = fn / (tp + fn) if (tp + fn) > 0 else 0.0

    try:
        auc_val = float(roc_auc_score(y_test_bin, bot_proba))
    except Exception:
        auc_val = 0.0

    # Platform metrics
    platform_metrics = compute_per_platform_metrics(df_test, y_test.values, y_pred, y_proba_arr)

    # === real_world_metrics.json ===
    metrics = {
        "phase": "D.11 Step 8",
        "combined": {
            "accuracy": round(acc, 6),
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "f1": round(f1, 6),
            "roc_auc": round(auc_val, 6),
            "fpr": round(fpr_val, 6),
            "fnr": round(fnr_val, 6),
        },
        "twitter": platform_metrics["twitter"],
        "instagram": platform_metrics["instagram"],
        "success_criteria": {
            "accuracy_target_met": acc >= TARGET_ACCURACY,
            "f1_target_met": f1 >= TARGET_F1,
            "fpr_target_met": fpr_val <= TARGET_FPR,
            "accuracy_stretch_met": acc >= STRETCH_ACCURACY,
            "f1_stretch_met": f1 >= STRETCH_F1,
            "fpr_stretch_met": fpr_val <= STRETCH_FPR,
        }
    }
    metrics_path = os.path.join(out_dir, "real_world_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=4)
    print(f"  [OK] {metrics_path}")

    # === confusion_matrix.png ===
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)
    classes = ["Genuine", "Bot"]
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(classes); ax.set_yticklabels(classes)
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black", fontsize=14, fontweight="bold")
    ax.set_title("D.11 Real-World Confusion Matrix", fontsize=13)
    ax.set_xlabel("Predicted Label"); ax.set_ylabel("True Label")
    plt.tight_layout()
    cm_path = os.path.join(out_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"  [OK] {cm_path}")

    # === roc_curve.png ===
    fpr_arr, tpr_arr, _ = roc_curve(y_test_bin, bot_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr_arr, tpr_arr, color="darkorange", lw=2, label=f"ROC (AUC={auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim([0.0, 1.0]); ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — D.11 Optimized Model")
    ax.legend(loc="lower right")
    plt.tight_layout()
    roc_path = os.path.join(out_dir, "roc_curve.png")
    plt.savefig(roc_path, dpi=150)
    plt.close()
    print(f"  [OK] {roc_path}")

    # === precision_recall_curve.png ===
    prec_arr, rec_arr, _ = precision_recall_curve(y_test_bin, bot_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec_arr, prec_arr, color="royalblue", lw=2, label="Precision-Recall")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve — D.11 Optimized Model")
    ax.legend(loc="lower left")
    plt.tight_layout()
    pr_path = os.path.join(out_dir, "precision_recall_curve.png")
    plt.savefig(pr_path, dpi=150)
    plt.close()
    print(f"  [OK] {pr_path}")

    return metrics


def run_overfitting_check(model, X_train, y_train, X_val, y_val, X_test, y_test, out_dir):
    """Generate overfitting_report.json with CV accuracy."""
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import cross_val_score
    import numpy as np

    preds_train = np.array(model.predict(X_train)).flatten().astype(int)
    preds_val = np.array(model.predict(X_val)).flatten().astype(int)
    preds_test = np.array(model.predict(X_test)).flatten().astype(int)

    train_acc = float(accuracy_score(y_train, preds_train))
    val_acc = float(accuracy_score(y_val, preds_val))
    test_acc = float(accuracy_score(y_test, preds_test))

    # 5-fold CV on train+val combined
    X_tv = pd.concat([X_train, X_val])
    y_tv = pd.concat([y_train, y_val])

    print("  Computing 5-fold CV accuracy for overfitting check...")
    from catboost import CatBoostClassifier
    cv_model = CatBoostClassifier(
        iterations=model.tree_count_,
        depth=6, learning_rate=0.08, random_seed=42, verbose=False
    )
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    cv_scores = cross_val_score(cv_model, X_tv.fillna(0), y_tv, cv=5, scoring="accuracy")
    cv_acc = float(np.mean(cv_scores))

    gap = train_acc - test_acc
    potential_overfit = gap > OVERFITTING_THRESHOLD

    report = {
        "phase": "D.11 Anti-Overfitting",
        "train_accuracy": round(train_acc, 6),
        "validation_accuracy": round(val_acc, 6),
        "test_accuracy": round(test_acc, 6),
        "cv_accuracy": round(cv_acc, 6),
        "cv_fold_scores": [round(float(s), 6) for s in cv_scores],
        "train_test_gap": round(float(gap), 6),
        "POTENTIAL_OVERFITTING": potential_overfit,
        "status": "POTENTIAL_OVERFITTING = TRUE" if potential_overfit else "NO_OVERFITTING_DETECTED"
    }

    out_path = os.path.join(out_dir, "overfitting_report.json")
    with open(out_path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=4)
    print(f"  [OK] Exported: {out_path}")
    return report


def generate_accuracy_optimization_pdf(out_dir, metrics, overfitting, ensemble, threshold, ablation, fi):
    """Generate the final accuracy_optimization_report.pdf."""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                         Table, TableStyle, Image, PageBreak)
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib import colors

        pdf_path = os.path.join(out_dir, "accuracy_optimization_report.pdf")
        doc = SimpleDocTemplate(pdf_path, pagesize=letter,
                                leftMargin=54, rightMargin=54, topMargin=54, bottomMargin=54)

        NAVY = colors.HexColor("#1A365D")
        BLUE = colors.HexColor("#2B6CB0")
        GREEN = colors.HexColor("#276749")
        RED = colors.HexColor("#C53030")
        DARK = colors.HexColor("#2D3748")
        LIGHT_BG = colors.HexColor("#EBF8FF")

        title_st = ParagraphStyle("T", fontName="Helvetica-Bold", fontSize=22, leading=26, textColor=NAVY, spaceAfter=6)
        sub_st = ParagraphStyle("S", fontName="Helvetica", fontSize=11, leading=14, textColor=DARK, spaceAfter=10)
        h1_st = ParagraphStyle("H1", fontName="Helvetica-Bold", fontSize=14, leading=18, textColor=NAVY, spaceBefore=12, spaceAfter=6)
        h2_st = ParagraphStyle("H2", fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=BLUE, spaceBefore=8, spaceAfter=4)
        body_st = ParagraphStyle("B", fontName="Helvetica", fontSize=10, leading=14, textColor=DARK, spaceAfter=4)
        ok_st = ParagraphStyle("OK", fontName="Helvetica-Bold", fontSize=11, textColor=GREEN)
        warn_st = ParagraphStyle("W", fontName="Helvetica-Bold", fontSize=11, textColor=RED)

        def make_table(data, col_widths=None):
            t = Table(data, colWidths=col_widths)
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]))
            return t

        story = []

        # Title
        story.append(Paragraph("SpamBot.ai — Phase D.11 Accuracy Optimization Report", title_st))
        story.append(Paragraph("Full model improvement framework: dataset audit → feature engineering → ensemble → threshold tuning", sub_st))
        story.append(Spacer(1, 8))

        combined = metrics.get("combined", {})
        phase_status = "PASS" if (
            combined.get("accuracy", 0) >= TARGET_ACCURACY and
            combined.get("f1", 0) >= TARGET_F1 and
            combined.get("fpr", 1.0) <= TARGET_FPR
        ) else "FAIL"
        st_style = ok_st if phase_status == "PASS" else warn_st
        story.append(Paragraph(f"PHASE D.11 STATUS: {phase_status}", st_style))
        story.append(Spacer(1, 10))

        # === Section 1: Combined Metrics ===
        story.append(Paragraph("1. Combined Dataset Performance", h1_st))
        m = combined
        crit = metrics.get("success_criteria", {})
        rows = [
            ["Metric", "Value", "Target", "Status"],
            ["Accuracy", f"{m.get('accuracy', 0):.4f}", f"≥{TARGET_ACCURACY:.0%}", "✓ PASS" if crit.get("accuracy_target_met") else "✗ FAIL"],
            ["F1 Score", f"{m.get('f1', 0):.4f}", f"≥{TARGET_F1:.0%}", "✓ PASS" if crit.get("f1_target_met") else "✗ FAIL"],
            ["Precision", f"{m.get('precision', 0):.4f}", "—", "—"],
            ["Recall", f"{m.get('recall', 0):.4f}", "—", "—"],
            ["ROC-AUC", f"{m.get('roc_auc', 0):.4f}" if m.get("roc_auc") else "N/A", "—", "—"],
            ["FPR", f"{m.get('fpr', 0):.4f}", f"≤{TARGET_FPR:.0%}", "✓ PASS" if crit.get("fpr_target_met") else "✗ FAIL"],
            ["FNR", f"{m.get('fnr', 0):.4f}", f"≤5%", "—"],
        ]
        story.append(make_table(rows, col_widths=[150, 100, 100, 100]))
        story.append(Spacer(1, 10))

        # === Section 2: Per-Platform Metrics ===
        story.append(Paragraph("2. Per-Platform Performance", h1_st))
        for plat_key in ["twitter", "instagram"]:
            pm = metrics.get(plat_key, {})
            story.append(Paragraph(f"{plat_key.capitalize()} ({pm.get('samples', 0)} samples)", h2_st))
            prows = [
                ["Accuracy", "Precision", "Recall", "F1", "FPR", "FNR"],
                [f"{pm.get('accuracy', 0):.4f}", f"{pm.get('precision', 0):.4f}",
                 f"{pm.get('recall', 0):.4f}", f"{pm.get('f1', 0):.4f}",
                 f"{pm.get('fpr', 0):.4f}", f"{pm.get('fnr', 0):.4f}"],
            ]
            story.append(make_table(prows, col_widths=[75, 75, 75, 75, 75, 75]))
            story.append(Spacer(1, 6))

        story.append(PageBreak())

        # === Section 3: Stretch Goals ===
        story.append(Paragraph("3. Stretch Goal Evaluation", h1_st))
        stretch_rows = [
            ["Metric", "Achieved", "Stretch Target", "Status"],
            ["Accuracy", f"{m.get('accuracy', 0):.4f}", f"≥{STRETCH_ACCURACY:.0%}", "✓ PASS" if crit.get("accuracy_stretch_met") else "✗ FAIL"],
            ["F1 Score", f"{m.get('f1', 0):.4f}", f"≥{STRETCH_F1:.0%}", "✓ PASS" if crit.get("f1_stretch_met") else "✗ FAIL"],
            ["FPR", f"{m.get('fpr', 0):.4f}", f"≤{STRETCH_FPR:.0%}", "✓ PASS" if crit.get("fpr_stretch_met") else "✗ FAIL"],
        ]
        story.append(make_table(stretch_rows, col_widths=[150, 100, 120, 80]))
        story.append(Spacer(1, 10))

        # === Section 4: Ensemble Results ===
        story.append(Paragraph("4. Ensemble Model Comparison", h1_st))
        ens_results = ensemble.get("results", {})
        ens_rows = [["Model", "Accuracy", "F1", "ROC-AUC"]]
        for model_name, mr in ens_results.items():
            if isinstance(mr, dict) and "f1" in mr:
                ens_rows.append([
                    model_name.replace("_", " ").title(),
                    f"{mr.get('accuracy', 0):.4f}",
                    f"{mr.get('f1', 0):.4f}",
                    f"{mr.get('roc_auc', 0):.4f}" if mr.get("roc_auc") else "N/A",
                ])
        story.append(make_table(ens_rows, col_widths=[160, 100, 100, 100]))
        story.append(Paragraph(f"Best Model: {ensemble.get('best_model', 'N/A')} (F1={ensemble.get('best_f1', 0):.4f})", body_st))
        story.append(Spacer(1, 10))

        # === Section 5: Threshold Results ===
        story.append(Paragraph("5. Threshold Tuning Results", h1_st))
        best_t = threshold.get("best_threshold", 0.50)
        best_t_metrics = threshold.get("best_metrics", {})
        thr_rows = [["Threshold", "F1", "Precision", "Recall", "FPR"]]
        for t_key, tr in threshold.get("results_by_threshold", {}).items():
            flag = " ← BEST" if float(t_key) == best_t else ""
            thr_rows.append([f"{t_key}{flag}",
                              f"{tr.get('f1', 0):.4f}",
                              f"{tr.get('precision', 0):.4f}",
                              f"{tr.get('recall', 0):.4f}",
                              f"{tr.get('fpr', 0):.4f}"])
        story.append(make_table(thr_rows, col_widths=[110, 80, 90, 90, 80]))
        story.append(Spacer(1, 10))

        # === Section 6: Anti-Overfitting ===
        story.append(Paragraph("6. Anti-Overfitting Analysis", h1_st))
        gap = overfitting.get("train_test_gap", 0)
        overfit_flag = overfitting.get("POTENTIAL_OVERFITTING", False)
        ov_rows = [
            ["Metric", "Value"],
            ["Train Accuracy", f"{overfitting.get('train_accuracy', 0):.4f}"],
            ["Validation Accuracy", f"{overfitting.get('validation_accuracy', 0):.4f}"],
            ["Test Accuracy", f"{overfitting.get('test_accuracy', 0):.4f}"],
            ["CV Accuracy (5-fold)", f"{overfitting.get('cv_accuracy', 0):.4f}"],
            ["Train-Test Gap", f"{gap:.4f}"],
            ["POTENTIAL_OVERFITTING", "TRUE" if overfit_flag else "FALSE"],
        ]
        story.append(make_table(ov_rows, col_widths=[200, 250]))
        story.append(Spacer(1, 8))
        if overfit_flag:
            story.append(Paragraph("⚠ WARNING: Train-Test gap > 5%. Review regularization.", warn_st))
        else:
            story.append(Paragraph("✓ No overfitting detected. Train-Test gap ≤ 5%.", ok_st))
        story.append(Spacer(1, 10))

        # === Embed Charts ===
        story.append(PageBreak())
        story.append(Paragraph("7. Visual Results", h1_st))
        cm_p = os.path.join(out_dir, "confusion_matrix.png")
        roc_p = os.path.join(out_dir, "roc_curve.png")
        pr_p = os.path.join(out_dir, "precision_recall_curve.png")
        charts = []
        if os.path.exists(cm_p): charts.append(Image(cm_p, width=155, height=125))
        if os.path.exists(roc_p): charts.append(Image(roc_p, width=155, height=125))
        if os.path.exists(pr_p): charts.append(Image(pr_p, width=155, height=125))
        if charts:
            story.append(Table([charts], colWidths=[165, 165, 165]))
        story.append(Spacer(1, 10))

        corr_p = os.path.join(out_dir, "correlation_matrix.png")
        if os.path.exists(corr_p):
            story.append(Paragraph("Feature Correlation Matrix (Top 20)", h2_st))
            story.append(Image(corr_p, width=450, height=380))

        doc.build(story)
        print(f"[OK] Exported: {pdf_path}")

    except ImportError:
        print("[WARN] reportlab not available — PDF skipped")


def main():
    print()
    print("=" * 60)
    print("PHASE D.11 — ACCURACY OPTIMIZATION PIPELINE")
    print("=" * 60)
    print(f"Data: {DATA_PATH}")
    print(f"Output: {OUT_DIR}")
    print()

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "models"), exist_ok=True)

    # ================================================================
    # STEP 1 — Dataset Quality Audit
    # ================================================================
    from experiments.accuracy_optimization.dataset_quality_audit import run_dataset_quality_audit
    step1 = run_step(1, "Dataset Quality Audit", run_dataset_quality_audit,
                     DATA_PATH, OUT_DIR)

    # ================================================================
    # STEP 2 — Feature Importance Analysis
    # ================================================================
    from experiments.accuracy_optimization.feature_importance import run_feature_importance
    step2 = run_step(2, "Feature Importance Analysis", run_feature_importance,
                     DATA_PATH, OUT_DIR)

    # ================================================================
    # STEP 3 — Feature Engineering + Ablation
    # ================================================================
    from experiments.accuracy_optimization.feature_engineering import run_feature_engineering, engineer_14_features
    step3 = run_step(3, "Feature Engineering & Ablation", run_feature_engineering,
                     DATA_PATH, OUT_DIR)

    # ================================================================
    # STEP 4 — Class Balancing
    # ================================================================
    from experiments.accuracy_optimization.class_balancing import run_class_balancing
    step4 = run_step(4, "Class Balancing (SMOTE/BorderlineSMOTE/ADASYN)", run_class_balancing,
                     DATA_PATH, OUT_DIR)

    # ================================================================
    # STEP 5 — Hyperparameter Tuning
    # ================================================================
    from experiments.accuracy_optimization.hyperparameter_tuning import run_hyperparameter_tuning
    step5 = run_step(5, "Hyperparameter Tuning (Optuna)", run_hyperparameter_tuning,
                     DATA_PATH, OUT_DIR, n_trials=20)

    # ================================================================
    # STEP 6 — Ensemble Optimizer
    # ================================================================
    from experiments.accuracy_optimization.ensemble_optimizer import run_ensemble_optimizer
    step6 = run_step(6, "Ensemble Optimizer", run_ensemble_optimizer,
                     DATA_PATH, OUT_DIR)

    # ================================================================
    # STEP 7 — Threshold Tuning
    # ================================================================
    from experiments.accuracy_optimization.threshold_tuning import run_threshold_tuning
    step7 = run_step(7, "Threshold Tuning", run_threshold_tuning,
                     DATA_PATH, OUT_DIR)

    # ================================================================
    # STEP 8 — Real World Benchmark + Overfitting Check
    # ================================================================
    print()
    print("=" * 60)
    print("STEP 8: Real World Benchmark + Final Evaluation")
    print("=" * 60)

    # Reload data and prepare final model
    df = pd.read_parquet(DATA_PATH)
    df = df[df["account_type"] != "unknown"].copy()
    df["target"] = pd.Categorical(df["account_type"]).codes

    feature_cols = [c for c in df.columns if c not in ["user_id", "account_type", "target"]]
    X = df[feature_cols].fillna(0)
    y = df["target"]

    from sklearn.model_selection import train_test_split
    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.17647, stratify=y_train_val, random_state=42)

    # Load best hyperparameters
    params_path = os.path.join(OUT_DIR, "best_catboost_params.json")
    cb_params = {"iterations": 300, "depth": 6, "learning_rate": 0.08, "random_seed": 42, "verbose": False}
    if os.path.exists(params_path):
        with open(params_path, "r") as fp:
            saved = json.load(fp)
        if "best_params" in saved:
            cb_params.update(saved["best_params"])
            cb_params["verbose"] = False

    print("  Training final optimized model...")
    from catboost import CatBoostClassifier
    final_model = CatBoostClassifier(**cb_params)
    final_model.fit(X_train_val, y_train_val, verbose=False)

    # Save experimental model
    model_path = os.path.join(OUT_DIR, "models", "catboost_experimental.cbm")
    final_model.save_model(model_path)
    print(f"  [OK] Saved: {model_path}")

    # Generate benchmark outputs
    df_test = df.loc[X_test.index]
    step8_metrics = generate_real_world_benchmark(OUT_DIR, final_model, feature_cols, df_test, y_test, None)

    # Overfitting check
    print("\n  Running anti-overfitting check...")
    ov_report = run_overfitting_check(final_model, X_train, y_train, X_val, y_val, X_test, y_test, OUT_DIR)

    # ================================================================
    # FINAL REPORT PDF
    # ================================================================
    print()
    print("=" * 60)
    print("Generating Final PDF Report...")
    print("=" * 60)

    # Load all generated reports for PDF
    ensemble_data = {}
    ep = os.path.join(OUT_DIR, "ensemble_comparison.json")
    if os.path.exists(ep):
        with open(ep) as fp:
            ensemble_data = json.load(fp)

    threshold_data = {}
    tp = os.path.join(OUT_DIR, "best_threshold.json")
    if os.path.exists(tp):
        with open(tp) as fp:
            threshold_data = json.load(fp)

    ablation_data = {}
    ap = os.path.join(OUT_DIR, "feature_ablation_report.json")
    if os.path.exists(ap):
        with open(ap) as fp:
            ablation_data = json.load(fp)

    fi_data = {}
    fip = os.path.join(OUT_DIR, "feature_importance_report.json")
    if os.path.exists(fip):
        with open(fip) as fp:
            fi_data = json.load(fp)

    generate_accuracy_optimization_pdf(OUT_DIR, step8_metrics, ov_report, ensemble_data, threshold_data, ablation_data, fi_data)

    # Copy accuracy optimization report to backend/experiments/ top level
    pdf_src = os.path.join(OUT_DIR, "accuracy_optimization_report.pdf")
    pdf_dst = os.path.join("backend", "experiments", "accuracy_optimization_report.pdf")
    if os.path.exists(pdf_src):
        shutil.copy(pdf_src, pdf_dst)

    # Copy real_world_metrics.json to real_world_validation directory
    metrics_dst = os.path.join("backend", "experiments", "real_world_validation", "real_world_metrics.json")
    metrics_src = os.path.join(OUT_DIR, "real_world_metrics.json")
    if os.path.exists(metrics_src):
        shutil.copy(metrics_src, metrics_dst)

    # ================================================================
    # FINAL PASS/FAIL REPORT
    # ================================================================
    combined = step8_metrics.get("combined", {})
    twitter = step8_metrics.get("twitter", {})
    instagram = step8_metrics.get("instagram", {})

    acc = combined.get("accuracy", 0)
    f1 = combined.get("f1", 0)
    prec = combined.get("precision", 0)
    rec = combined.get("recall", 0)
    auc = combined.get("roc_auc", 0)
    fpr = combined.get("fpr", 1.0)
    fnr = combined.get("fnr", 1.0)

    target_met = acc >= TARGET_ACCURACY and f1 >= TARGET_F1 and fpr <= TARGET_FPR
    stretch_met = acc >= STRETCH_ACCURACY and f1 >= STRETCH_F1 and fpr <= STRETCH_FPR
    phase_status = "PASS" if target_met else "FAIL"

    overfit_flag = ov_report.get("POTENTIAL_OVERFITTING", False)

    print()
    print("=" * 60)
    print("PHASE D.11 — FINAL STATUS REPORT")
    print("=" * 60)
    print()
    print("COMBINED DATASET METRICS")
    print(f"  Accuracy  : {acc:.4f} ({acc:.2%})   [Target ≥{TARGET_ACCURACY:.0%}]  {'✓ PASS' if acc >= TARGET_ACCURACY else '✗ FAIL'}")
    print(f"  Precision : {prec:.4f} ({prec:.2%})")
    print(f"  Recall    : {rec:.4f} ({rec:.2%})")
    print(f"  F1 Score  : {f1:.4f} ({f1:.2%})   [Target ≥{TARGET_F1:.0%}]  {'✓ PASS' if f1 >= TARGET_F1 else '✗ FAIL'}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"  FPR       : {fpr:.4f} ({fpr:.2%})   [Target ≤{TARGET_FPR:.0%}]  {'✓ PASS' if fpr <= TARGET_FPR else '✗ FAIL'}")
    print(f"  FNR       : {fnr:.4f} ({fnr:.2%})")
    print()
    print("TWITTER METRICS")
    print(f"  Accuracy  : {twitter.get('accuracy', 0):.4f}")
    print(f"  F1        : {twitter.get('f1', 0):.4f}")
    print(f"  FPR       : {twitter.get('fpr', 0):.4f}")
    print()
    print("INSTAGRAM METRICS")
    print(f"  Accuracy  : {instagram.get('accuracy', 0):.4f}")
    print(f"  F1        : {instagram.get('f1', 0):.4f}")
    print(f"  FPR       : {instagram.get('fpr', 0):.4f}")
    print()
    print("ANTI-OVERFITTING")
    print(f"  Train Acc  : {ov_report.get('train_accuracy', 0):.4f}")
    print(f"  Val Acc    : {ov_report.get('validation_accuracy', 0):.4f}")
    print(f"  Test Acc   : {ov_report.get('test_accuracy', 0):.4f}")
    print(f"  CV Acc     : {ov_report.get('cv_accuracy', 0):.4f}")
    print(f"  Gap        : {ov_report.get('train_test_gap', 0):.4f}")
    print(f"  POTENTIAL_OVERFITTING = {'TRUE' if overfit_flag else 'FALSE'}")
    print()
    print("STRETCH GOALS")
    print(f"  Accuracy ≥ {STRETCH_ACCURACY:.0%}: {'✓ PASS' if acc >= STRETCH_ACCURACY else '✗ FAIL'} ({acc:.2%})")
    print(f"  F1 ≥ {STRETCH_F1:.0%}:       {'✓ PASS' if f1 >= STRETCH_F1 else '✗ FAIL'} ({f1:.2%})")
    print(f"  FPR ≤ {STRETCH_FPR:.0%}:      {'✓ PASS' if fpr <= STRETCH_FPR else '✗ FAIL'} ({fpr:.2%})")
    print()
    print("DELIVERABLES")
    deliverables = [
        "dataset_quality_report.json",
        "dataset_quality_report.pdf",
        "global_shap_analysis.json",
        "feature_importance_report.json",
        "feature_redundancy_report.json",
        "correlation_matrix.png",
        "feature_ablation_report.json",
        "class_balancing_report.json",
        "best_catboost_params.json",
        "ensemble_comparison.json",
        "best_threshold.json",
        "real_world_results.csv",
        "real_world_predictions.json",
        "real_world_metrics.json",
        "overfitting_report.json",
        "confusion_matrix.png",
        "roc_curve.png",
        "precision_recall_curve.png",
        "accuracy_optimization_report.pdf",
    ]
    for d in deliverables:
        path = os.path.join(OUT_DIR, d)
        exists = os.path.exists(path)
        size = os.path.getsize(path) if exists else 0
        status = f"✓ ({size:,} bytes)" if exists else "✗ MISSING"
        print(f"  {d:45s} {status}")

    # Feature drift report (from real_world_validation)
    drift_path = os.path.join("backend", "experiments", "real_world_validation", "feature_drift_report.json")
    exists = os.path.exists(drift_path)
    print(f"  {'feature_drift_report.json':45s} {'✓' if exists else '✗ MISSING (run D.10)'}")

    print()
    print("=" * 60)
    print(f"  PHASE D.11 STATUS: {phase_status}")
    print("=" * 60)
    if phase_status == "FAIL":
        print("  Targets not met:")
        if acc < TARGET_ACCURACY:
            print(f"    [FAIL] Accuracy {acc:.2%} < {TARGET_ACCURACY:.0%}")
        if f1 < TARGET_F1:
            print(f"    [FAIL] F1 {f1:.2%} < {TARGET_F1:.0%}")
        if fpr > TARGET_FPR:
            print(f"    [FAIL] FPR {fpr:.2%} > {TARGET_FPR:.0%}")
    else:
        print("  All targets met.")
        if stretch_met:
            print("  ★ STRETCH GOALS ALSO MET!")

    return phase_status


if __name__ == "__main__":
    status = main()
    sys.exit(0 if status == "PASS" else 1)
