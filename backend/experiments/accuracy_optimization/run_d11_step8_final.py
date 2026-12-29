"""
PHASE D.11 — STEP 8 ONLY (Resume from Step 7 completion)
Generates all final deliverables without re-running Steps 1-7.
"""

import os
import sys
import json
import shutil
import numpy as np
import pandas as pd

# Path setup
BACKEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, BACKEND_DIR)
REPO_ROOT = os.path.abspath(os.path.join(BACKEND_DIR, ".."))
os.chdir(REPO_ROOT)

OUT_DIR = os.path.join("backend", "experiments", "accuracy_optimization")
DATA_PATH = os.path.join("backend", "datasets", "features", "master_feature_matrix.parquet")

TARGET_ACCURACY = 0.95
TARGET_F1 = 0.90
TARGET_FPR = 0.05
STRETCH_ACCURACY = 0.98
STRETCH_F1 = 0.95
STRETCH_FPR = 0.02
OVERFITTING_THRESHOLD = 0.05


def compute_per_platform_metrics(df, y_true, y_pred, y_proba_arr):
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

    def platform_metrics(mask, label):
        if mask.sum() == 0:
            return {"platform": label, "samples": 0, "note": "no samples"}
        yt = y_true[mask]
        yp = y_pred[mask]
        yprob = y_proba_arr[mask] if y_proba_arr is not None else None

        acc = float(accuracy_score(yt, yp))
        prec = float(precision_score(yt, yp, average="macro", zero_division=0))
        rec = float(recall_score(yt, yp, average="macro", zero_division=0))
        f1 = float(f1_score(yt, yp, average="macro", zero_division=0))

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
            "platform": label, "samples": int(mask.sum()),
            "accuracy": round(acc, 6), "precision": round(prec, 6),
            "recall": round(rec, 6), "f1": round(f1, 6),
            "roc_auc": round(auc, 6) if auc else None,
            "fpr": round(fpr, 6), "fnr": round(fnr, 6),
        }

    if "platform" in df.columns:
        tw_mask = (df["platform"] == "twitter").values
        ig_mask = (df["platform"] == "instagram").values
    else:
        ig_types = {"instagram_bot", "ig_bot", "ig_fake", "instagram_fake"}
        tw_mask = np.array([str(t).lower() not in ig_types for t in df["account_type"].values])
        ig_mask = ~tw_mask

    combined_mask = np.ones(len(y_true), dtype=bool)
    return {
        "twitter": platform_metrics(tw_mask, "Twitter"),
        "instagram": platform_metrics(ig_mask, "Instagram"),
        "combined": platform_metrics(combined_mask, "Combined"),
    }


def main():
    print()
    print("=" * 60)
    print("PHASE D.11 STEP 8 — Real-World Benchmark + Final Report")
    print("=" * 60)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                  f1_score, roc_auc_score, confusion_matrix,
                                  roc_curve, precision_recall_curve)
    from catboost import CatBoostClassifier

    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "models"), exist_ok=True)

    # Load dataset
    df = pd.read_parquet(DATA_PATH)
    df = df[df["account_type"] != "unknown"].copy()
    df["target"] = pd.Categorical(df["account_type"]).codes

    feature_cols = [c for c in df.columns if c not in ["user_id", "account_type", "target"]]
    X = df[feature_cols].fillna(0)
    y = df["target"]

    X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.17647, stratify=y_train_val, random_state=42)

    print(f"  Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # Load best hyperparameters from Step 5
    params_path = os.path.join(OUT_DIR, "best_catboost_params.json")
    cb_params = {"iterations": 300, "depth": 6, "learning_rate": 0.08, "random_seed": 42, "verbose": False}
    if os.path.exists(params_path):
        with open(params_path) as fp:
            saved = json.load(fp)
        if "best_params" in saved:
            cb_params.update(saved["best_params"])
            cb_params["verbose"] = False
    print(f"  Using best params from Step 5: depth={cb_params.get('depth')}, lr={cb_params.get('learning_rate', 0.08):.4f}, iters={cb_params.get('iterations')}")

    # Train final model
    print("  Training final optimized CatBoost model...")
    final_model = CatBoostClassifier(**cb_params)
    final_model.fit(X_train_val, y_train_val, verbose=False)

    model_path = os.path.join(OUT_DIR, "models", "catboost_experimental.cbm")
    final_model.save_model(model_path)
    print(f"  [OK] Saved experimental model: {model_path}")

    # Predictions
    y_pred = np.array(final_model.predict(X_test)).flatten().astype(int)
    y_proba_arr = final_model.predict_proba(X_test)

    # === real_world_results.csv ===
    results_rows = []
    for i in range(len(X_test)):
        results_rows.append({
            "index": i,
            "true_label": int(y_test.iloc[i]),
            "predicted_label": int(y_pred[i]),
            "bot_probability": round(float(1.0 - y_proba_arr[i, 0]), 6),
            "genuine_probability": round(float(y_proba_arr[i, 0]), 6),
        })
    results_df = pd.DataFrame(results_rows)
    csv_path = os.path.join(OUT_DIR, "real_world_results.csv")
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
    pred_path = os.path.join(OUT_DIR, "real_world_predictions.json")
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
    df_test_df = df.loc[X_test.index]
    platform_m = compute_per_platform_metrics(df_test_df, y_test.values, y_pred, y_proba_arr)

    # === real_world_metrics.json ===
    metrics = {
        "phase": "D.11 Step 8",
        "combined": {
            "accuracy": round(acc, 6), "precision": round(prec, 6),
            "recall": round(rec, 6), "f1": round(f1, 6),
            "roc_auc": round(auc_val, 6), "fpr": round(fpr_val, 6), "fnr": round(fnr_val, 6),
        },
        "twitter": platform_m["twitter"],
        "instagram": platform_m["instagram"],
        "success_criteria": {
            "accuracy_target_met": bool(acc >= TARGET_ACCURACY),
            "f1_target_met": bool(f1 >= TARGET_F1),
            "fpr_target_met": bool(fpr_val <= TARGET_FPR),
            "accuracy_stretch_met": bool(acc >= STRETCH_ACCURACY),
            "f1_stretch_met": bool(f1 >= STRETCH_F1),
            "fpr_stretch_met": bool(fpr_val <= STRETCH_FPR),
        }
    }
    metrics_path = os.path.join(OUT_DIR, "real_world_metrics.json")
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
    cm_path = os.path.join(OUT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150); plt.close()
    print(f"  [OK] {cm_path}")

    # === roc_curve.png ===
    fpr_arr, tpr_arr, _ = roc_curve(y_test_bin, bot_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr_arr, tpr_arr, color="darkorange", lw=2, label=f"ROC (AUC={auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlim([0.0, 1.0]); ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve -- D.11 Optimized Model")
    ax.legend(loc="lower right")
    plt.tight_layout()
    roc_path = os.path.join(OUT_DIR, "roc_curve.png")
    plt.savefig(roc_path, dpi=150); plt.close()
    print(f"  [OK] {roc_path}")

    # === precision_recall_curve.png ===
    prec_arr, rec_arr, _ = precision_recall_curve(y_test_bin, bot_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(rec_arr, prec_arr, color="royalblue", lw=2, label="Precision-Recall")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve -- D.11 Optimized Model")
    ax.legend(loc="lower left")
    plt.tight_layout()
    pr_path = os.path.join(OUT_DIR, "precision_recall_curve.png")
    plt.savefig(pr_path, dpi=150); plt.close()
    print(f"  [OK] {pr_path}")

    # === Overfitting Report ===
    print("\n  Computing 5-fold CV accuracy for overfitting check...")
    preds_train = np.array(final_model.predict(X_train)).flatten().astype(int)
    preds_val = np.array(final_model.predict(X_val)).flatten().astype(int)
    preds_test = np.array(final_model.predict(X_test)).flatten().astype(int)

    train_acc = float(accuracy_score(y_train, preds_train))
    val_acc_ov = float(accuracy_score(y_val, preds_val))
    test_acc_ov = float(accuracy_score(y_test, preds_test))

    X_tv = pd.concat([X_train, X_val])
    y_tv = pd.concat([y_train, y_val])
    cv_model = CatBoostClassifier(
        iterations=final_model.tree_count_,
        depth=cb_params.get("depth", 6),
        learning_rate=cb_params.get("learning_rate", 0.08),
        random_seed=42, verbose=False
    )
    cv_scores = cross_val_score(cv_model, X_tv.fillna(0), y_tv, cv=5, scoring="accuracy")
    cv_acc = float(np.mean(cv_scores))

    gap = train_acc - test_acc_ov
    potential_overfit = bool(gap > OVERFITTING_THRESHOLD)

    ov_report = {
        "phase": "D.11 Anti-Overfitting",
        "train_accuracy": round(train_acc, 6),
        "validation_accuracy": round(val_acc_ov, 6),
        "test_accuracy": round(test_acc_ov, 6),
        "cv_accuracy": round(cv_acc, 6),
        "cv_fold_scores": [round(float(s), 6) for s in cv_scores],
        "train_test_gap": round(float(gap), 6),
        "POTENTIAL_OVERFITTING": potential_overfit,
        "status": "POTENTIAL_OVERFITTING = TRUE" if potential_overfit else "NO_OVERFITTING_DETECTED"
    }
    ov_path = os.path.join(OUT_DIR, "overfitting_report.json")
    with open(ov_path, "w", encoding="utf-8") as fp:
        json.dump(ov_report, fp, indent=4)
    print(f"  [OK] {ov_path}")

    # === Generate Final PDF ===
    print("\n  Generating accuracy_optimization_report.pdf...")
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer,
                                         Table, TableStyle, Image, PageBreak)
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib import colors

        NAVY = colors.HexColor("#1A365D")
        BLUE = colors.HexColor("#2B6CB0")
        GREEN = colors.HexColor("#276749")
        RED = colors.HexColor("#C53030")
        DARK = colors.HexColor("#2D3748")
        LIGHT_BG = colors.HexColor("#EBF8FF")

        pdf_path = os.path.join(OUT_DIR, "accuracy_optimization_report.pdf")
        doc = SimpleDocTemplate(pdf_path, pagesize=letter,
                                leftMargin=54, rightMargin=54, topMargin=54, bottomMargin=54)

        t_st = ParagraphStyle("T", fontName="Helvetica-Bold", fontSize=22, leading=26, textColor=NAVY, spaceAfter=6)
        s_st = ParagraphStyle("S", fontName="Helvetica", fontSize=10, leading=14, textColor=DARK, spaceAfter=8)
        h1_st = ParagraphStyle("H1", fontName="Helvetica-Bold", fontSize=14, leading=18, textColor=NAVY, spaceBefore=12, spaceAfter=6)
        h2_st = ParagraphStyle("H2", fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=BLUE, spaceBefore=8, spaceAfter=4)
        ok_st = ParagraphStyle("OK", fontName="Helvetica-Bold", fontSize=12, textColor=GREEN)
        warn_st = ParagraphStyle("W", fontName="Helvetica-Bold", fontSize=12, textColor=RED)

        def make_table(data, col_widths=None):
            t = Table(data, colWidths=col_widths)
            t.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]))
            return t

        story = []
        story.append(Paragraph("SpamBot.ai -- Phase D.11 Accuracy Optimization Report", t_st))
        story.append(Paragraph("Dataset Audit | Feature Engineering | Ensemble | Threshold Tuning | Anti-Overfitting", s_st))
        story.append(Spacer(1, 8))

        crit = metrics["success_criteria"]
        phase_pass = crit["accuracy_target_met"] and crit["f1_target_met"] and crit["fpr_target_met"]
        story.append(Paragraph(f"PHASE D.11 STATUS: {'PASS' if phase_pass else 'FAIL'}", ok_st if phase_pass else warn_st))
        story.append(Spacer(1, 10))

        # Section 1: Combined Metrics
        story.append(Paragraph("1. Combined Dataset Performance", h1_st))
        m = metrics["combined"]
        rows = [
            ["Metric", "Measured Value", "Target", "Status"],
            ["Accuracy", f"{m['accuracy']:.6f}  ({m['accuracy']:.2%})", f">= {TARGET_ACCURACY:.0%}", "PASS" if crit["accuracy_target_met"] else "FAIL"],
            ["F1 Score", f"{m['f1']:.6f}  ({m['f1']:.2%})", f">= {TARGET_F1:.0%}", "PASS" if crit["f1_target_met"] else "FAIL"],
            ["Precision", f"{m['precision']:.6f}  ({m['precision']:.2%})", "--", "--"],
            ["Recall", f"{m['recall']:.6f}  ({m['recall']:.2%})", "--", "--"],
            ["ROC-AUC", f"{m['roc_auc']:.6f}" if m.get("roc_auc") else "N/A", "--", "--"],
            ["FPR", f"{m['fpr']:.6f}  ({m['fpr']:.2%})", f"<= {TARGET_FPR:.0%}", "PASS" if crit["fpr_target_met"] else "FAIL"],
            ["FNR", f"{m['fnr']:.6f}  ({m['fnr']:.2%})", "--", "--"],
        ]
        story.append(make_table(rows, col_widths=[100, 160, 100, 90]))
        story.append(Spacer(1, 10))

        # Section 2: Per-Platform
        story.append(Paragraph("2. Per-Platform Performance", h1_st))
        for pk in ["twitter", "instagram"]:
            pm = metrics.get(pk, {})
            story.append(Paragraph(f"{pk.capitalize()}  ({pm.get('samples', 0)} test samples)", h2_st))
            prows = [
                ["Accuracy", "Precision", "Recall", "F1", "FPR", "FNR"],
                [f"{pm.get('accuracy',0):.4f}", f"{pm.get('precision',0):.4f}",
                 f"{pm.get('recall',0):.4f}", f"{pm.get('f1',0):.4f}",
                 f"{pm.get('fpr',0):.4f}", f"{pm.get('fnr',0):.4f}"],
            ]
            story.append(make_table(prows, col_widths=[75]*6))
            story.append(Spacer(1, 6))

        story.append(PageBreak())

        # Section 3: Stretch Goals
        story.append(Paragraph("3. Stretch Goal Evaluation", h1_st))
        stretch_rows = [
            ["Metric", "Achieved", "Stretch Target", "Status"],
            ["Accuracy", f"{m['accuracy']:.4f}", f">= {STRETCH_ACCURACY:.0%}", "PASS" if crit["accuracy_stretch_met"] else "FAIL"],
            ["F1 Score", f"{m['f1']:.4f}", f">= {STRETCH_F1:.0%}", "PASS" if crit["f1_stretch_met"] else "FAIL"],
            ["FPR", f"{m['fpr']:.4f}", f"<= {STRETCH_FPR:.0%}", "PASS" if crit["fpr_stretch_met"] else "FAIL"],
        ]
        story.append(make_table(stretch_rows, col_widths=[120, 120, 140, 80]))
        story.append(Spacer(1, 10))

        # Section 4: Anti-Overfitting
        story.append(Paragraph("4. Anti-Overfitting Analysis", h1_st))
        ov_rows = [
            ["Metric", "Value"],
            ["Train Accuracy", f"{ov_report['train_accuracy']:.6f}  ({ov_report['train_accuracy']:.2%})"],
            ["Validation Accuracy", f"{ov_report['validation_accuracy']:.6f}  ({ov_report['validation_accuracy']:.2%})"],
            ["Test Accuracy", f"{ov_report['test_accuracy']:.6f}  ({ov_report['test_accuracy']:.2%})"],
            ["5-Fold CV Accuracy", f"{ov_report['cv_accuracy']:.6f}  ({ov_report['cv_accuracy']:.2%})"],
            ["CV Fold Scores", str(ov_report['cv_fold_scores'])],
            ["Train-Test Gap", f"{ov_report['train_test_gap']:.6f}  (Threshold: {OVERFITTING_THRESHOLD:.0%})"],
            ["POTENTIAL_OVERFITTING", "TRUE" if ov_report["POTENTIAL_OVERFITTING"] else "FALSE"],
        ]
        story.append(make_table(ov_rows, col_widths=[180, 280]))
        story.append(Spacer(1, 6))
        if ov_report["POTENTIAL_OVERFITTING"]:
            story.append(Paragraph("WARNING: Train-Test gap > 5%. Regularization review recommended.", warn_st))
        else:
            story.append(Paragraph("No overfitting detected. Train-Test gap within 5% threshold.", ok_st))
        story.append(Spacer(1, 10))

        # Section 5: Ensemble
        story.append(Paragraph("5. Ensemble Comparison", h1_st))
        ep = os.path.join(OUT_DIR, "ensemble_comparison.json")
        if os.path.exists(ep):
            with open(ep) as fp:
                ens = json.load(fp)
            ens_rows = [["Model", "Accuracy", "F1", "ROC-AUC"]]
            for mn, mr in ens.get("results", {}).items():
                if isinstance(mr, dict) and "f1" in mr:
                    ens_rows.append([
                        mn.replace("_", " ").title(),
                        f"{mr.get('accuracy',0):.4f}",
                        f"{mr.get('f1',0):.4f}",
                        f"{mr.get('roc_auc',0):.4f}" if mr.get("roc_auc") else "N/A",
                    ])
            story.append(make_table(ens_rows, col_widths=[180, 100, 100, 100]))
            story.append(Paragraph(f"Best Model: {ens.get('best_model','N/A')} (F1={ens.get('best_f1',0):.4f})", s_st))
        story.append(Spacer(1, 10))

        # Section 6: Threshold
        story.append(Paragraph("6. Threshold Tuning (0.50 to 0.80)", h1_st))
        tp_path = os.path.join(OUT_DIR, "best_threshold.json")
        if os.path.exists(tp_path):
            with open(tp_path) as fp:
                thr = json.load(fp)
            best_t = thr.get("best_threshold", 0.5)
            thr_rows = [["Threshold", "F1", "Precision", "Recall", "FPR", "FNR"]]
            for t_key, tr in thr.get("results_by_threshold", {}).items():
                flag = " [BEST]" if float(t_key) == best_t else ""
                thr_rows.append([f"{t_key}{flag}",
                                  f"{tr.get('f1',0):.4f}", f"{tr.get('precision',0):.4f}",
                                  f"{tr.get('recall',0):.4f}", f"{tr.get('fpr',0):.4f}",
                                  f"{tr.get('fnr',0):.4f}"])
            story.append(make_table(thr_rows, col_widths=[100, 75, 80, 75, 75, 75]))
        story.append(Spacer(1, 10))

        # Visual Charts
        story.append(PageBreak())
        story.append(Paragraph("7. Visual Results", h1_st))
        charts = []
        for fn in ["confusion_matrix.png", "roc_curve.png", "precision_recall_curve.png"]:
            p = os.path.join(OUT_DIR, fn)
            if os.path.exists(p):
                charts.append(Image(p, width=155, height=125))
        if charts:
            story.append(Table([charts], colWidths=[165]*len(charts)))
        story.append(Spacer(1, 10))
        corr_p = os.path.join(OUT_DIR, "correlation_matrix.png")
        if os.path.exists(corr_p):
            story.append(Paragraph("Feature Correlation Matrix (Top 20 Features)", h2_st))
            story.append(Image(corr_p, width=450, height=370))

        doc.build(story)
        print(f"  [OK] {pdf_path}")

        # Copy to experiments root
        shutil.copy(pdf_path, os.path.join("backend", "experiments", "accuracy_optimization_report.pdf"))

    except ImportError as e:
        print(f"  [WARN] reportlab not available: {e}")

    # Copy metrics to real_world_validation
    metrics_dst = os.path.join("backend", "experiments", "real_world_validation", "real_world_metrics.json")
    shutil.copy(metrics_path, metrics_dst)
    print(f"  [OK] Copied metrics to {metrics_dst}")

    # ================================================================
    # FINAL STATUS REPORT
    # ================================================================
    combined = metrics["combined"]
    twitter_m = metrics.get("twitter", {})
    instagram_m = metrics.get("instagram", {})
    crit = metrics["success_criteria"]

    acc_v = combined["accuracy"]
    f1_v = combined["f1"]
    prec_v = combined["precision"]
    rec_v = combined["recall"]
    auc_v = combined.get("roc_auc", 0)
    fpr_v = combined["fpr"]
    fnr_v = combined["fnr"]

    phase_status = "PASS" if (crit["accuracy_target_met"] and crit["f1_target_met"] and crit["fpr_target_met"]) else "FAIL"
    stretch_met = crit["accuracy_stretch_met"] and crit["f1_stretch_met"] and crit["fpr_stretch_met"]

    print()
    print("=" * 60)
    print("PHASE D.11 -- FINAL STATUS REPORT")
    print("=" * 60)
    print()
    print("COMBINED DATASET METRICS (Exact Measured Values)")
    print(f"  Accuracy  : {acc_v:.6f}  ({acc_v:.2%})   [Target >= {TARGET_ACCURACY:.0%}]  {'PASS' if crit['accuracy_target_met'] else 'FAIL'}")
    print(f"  Precision : {prec_v:.6f}  ({prec_v:.2%})")
    print(f"  Recall    : {rec_v:.6f}  ({rec_v:.2%})")
    print(f"  F1 Score  : {f1_v:.6f}  ({f1_v:.2%})   [Target >= {TARGET_F1:.0%}]  {'PASS' if crit['f1_target_met'] else 'FAIL'}")
    print(f"  ROC-AUC   : {auc_v:.6f}")
    print(f"  FPR       : {fpr_v:.6f}  ({fpr_v:.2%})   [Target <= {TARGET_FPR:.0%}]  {'PASS' if crit['fpr_target_met'] else 'FAIL'}")
    print(f"  FNR       : {fnr_v:.6f}  ({fnr_v:.2%})")
    print()
    print("TWITTER METRICS")
    print(f"  Samples   : {twitter_m.get('samples', 0)}")
    print(f"  Accuracy  : {twitter_m.get('accuracy', 0):.6f}  ({twitter_m.get('accuracy', 0):.2%})")
    print(f"  F1        : {twitter_m.get('f1', 0):.6f}")
    print(f"  FPR       : {twitter_m.get('fpr', 0):.6f}")
    print()
    print("INSTAGRAM METRICS")
    print(f"  Samples   : {instagram_m.get('samples', 0)}")
    print(f"  Accuracy  : {instagram_m.get('accuracy', 0):.6f}  ({instagram_m.get('accuracy', 0):.2%})")
    print(f"  F1        : {instagram_m.get('f1', 0):.6f}")
    print(f"  FPR       : {instagram_m.get('fpr', 0):.6f}")
    print()
    print("ANTI-OVERFITTING")
    print(f"  Train Accuracy  : {ov_report['train_accuracy']:.6f}  ({ov_report['train_accuracy']:.2%})")
    print(f"  Val Accuracy    : {ov_report['validation_accuracy']:.6f}  ({ov_report['validation_accuracy']:.2%})")
    print(f"  Test Accuracy   : {ov_report['test_accuracy']:.6f}  ({ov_report['test_accuracy']:.2%})")
    print(f"  CV Accuracy     : {ov_report['cv_accuracy']:.6f}  ({ov_report['cv_accuracy']:.2%})")
    print(f"  Train-Test Gap  : {ov_report['train_test_gap']:.6f}")
    print(f"  POTENTIAL_OVERFITTING = {'TRUE' if ov_report['POTENTIAL_OVERFITTING'] else 'FALSE'}")
    print()
    print("STRETCH GOALS")
    print(f"  Accuracy >= {STRETCH_ACCURACY:.0%}: {'PASS' if crit['accuracy_stretch_met'] else 'FAIL'}  ({acc_v:.2%})")
    print(f"  F1 >= {STRETCH_F1:.0%}:       {'PASS' if crit['f1_stretch_met'] else 'FAIL'}  ({f1_v:.2%})")
    print(f"  FPR <= {STRETCH_FPR:.0%}:      {'PASS' if crit['fpr_stretch_met'] else 'FAIL'}  ({fpr_v:.2%})")
    print()
    print("DELIVERABLES")
    deliverables = [
        "dataset_quality_report.json", "dataset_quality_report.pdf",
        "global_shap_analysis.json", "feature_importance_report.json",
        "feature_redundancy_report.json", "correlation_matrix.png",
        "feature_ablation_report.json", "class_balancing_report.json",
        "best_catboost_params.json", "ensemble_comparison.json",
        "best_threshold.json", "real_world_results.csv",
        "real_world_predictions.json", "real_world_metrics.json",
        "overfitting_report.json", "confusion_matrix.png",
        "roc_curve.png", "precision_recall_curve.png",
        "accuracy_optimization_report.pdf",
    ]
    for d in deliverables:
        path = os.path.join(OUT_DIR, d)
        ex = os.path.exists(path)
        sz = os.path.getsize(path) if ex else 0
        st = f"OK  ({sz:,} bytes)" if ex else "MISSING"
        print(f"  {d:45s} {st}")

    drift_path = os.path.join("backend", "experiments", "real_world_validation", "feature_drift_report.json")
    print(f"  {'feature_drift_report.json':45s} {'OK (from D.10)' if os.path.exists(drift_path) else 'MISSING (run D.10 benchmark)'}")

    print()
    print("=" * 60)
    print(f"  PHASE D.11 STATUS: {phase_status}")
    if phase_status == "FAIL":
        if not crit["accuracy_target_met"]:
            print(f"    [FAIL] Accuracy {acc_v:.2%} < {TARGET_ACCURACY:.0%}")
        if not crit["f1_target_met"]:
            print(f"    [FAIL] F1 {f1_v:.2%} < {TARGET_F1:.0%}")
        if not crit["fpr_target_met"]:
            print(f"    [FAIL] FPR {fpr_v:.2%} > {TARGET_FPR:.0%}")
    else:
        print("  All targets met.")
        if stretch_met:
            print("  *** STRETCH GOALS ALSO MET! ***")
    print("=" * 60)

    return phase_status


if __name__ == "__main__":
    status = main()
    sys.exit(0 if status == "PASS" else 1)
