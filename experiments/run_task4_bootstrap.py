"""
run_task4_bootstrap.py -- True Capture-File Clustered Bootstrap for Bi-EdgeTrust Headline Metrics.

Resamples the 169 capture files with replacement across B=2000 iterations.
Pre-aggregates confusion matrix elements per capture file for exact, efficient resampling.
Exports: results/raw/task4_file_clustered_bootstrap.csv.

Strict rules:
  - Zero em-dashes and zero en-dashes.
  - Pure CSV traceability.
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, matthews_corrcoef, roc_auc_score
import lightgbm as lgb

sys.path.insert(0, os.path.abspath("."))
from experiments.common import (
    load_dataset, fit_normalization, apply_normalization,
    TOP_14_FEATURES, BiEdgeTrustEvaluator
)
from weighters.weighters import get_weighter

def run_task4_bootstrap():
    print("=" * 80)
    print("RUNNING TASK 4(d): TRUE CAPTURE-FILE CLUSTERED BOOTSTRAP (169 FILES, B=2000)")
    print("=" * 80)
    t0 = time.time()
    
    raw_dir = "results/raw"
    os.makedirs(raw_dir, exist_ok=True)
    
    full_df, _, _, _ = load_dataset()
    X_full = full_df[TOP_14_FEATURES].to_numpy(dtype=float)
    y_full = full_df["binary_label"].to_numpy(dtype=int)
    file_idx_full = full_df["file_idx"].to_numpy(dtype=int)
    unique_files = np.unique(file_idx_full)
    n_files = len(unique_files)
    print(f"Loaded {len(full_df)} flows across {n_files} files.")
    
    # Generate out-of-fold predictions using 5-fold CV (seed 2026)
    n_folds = 5
    rng = np.random.default_rng(2026)
    shuffled_files = rng.permutation(unique_files)
    file_folds = np.array_split(shuffled_files, n_folds)
    
    schemes = ["equal", "entropy", "critic"]
    
    # Pre-allocate arrays for all 933,735 flows
    oof_preds = {s: np.zeros(len(full_df), dtype=int) for s in schemes}
    oof_scores = {s: np.zeros(len(full_df), dtype=float) for s in schemes}
    
    for fold in range(n_folds):
        t_f = time.time()
        test_files = set(file_folds[fold])
        train_files = set(unique_files) - test_files
        
        test_mask = np.isin(file_idx_full, list(test_files))
        train_mask = np.isin(file_idx_full, list(train_files))
        
        X_tr, y_tr = X_full[train_mask], y_full[train_mask]
        X_te = X_full[test_mask]
        
        # Fit LightGBM
        lgb_model = lgb.LGBMClassifier(
            n_estimators=100, max_depth=6, random_state=2026, verbosity=-1, n_jobs=-1
        )
        lgb_model.fit(X_tr, y_tr)
        q_te = lgb_model.predict_proba(X_te)[:, 1]
        
        bounds = fit_normalization(X_tr, TOP_14_FEATURES)
        X_tr_norm = apply_normalization(X_tr, bounds, TOP_14_FEATURES)
        X_te_norm = apply_normalization(X_te, bounds, TOP_14_FEATURES)
        
        ref_idx = rng.choice(len(X_tr_norm), size=min(600, len(X_tr_norm)), replace=False)
        X_ref = X_tr_norm[ref_idx]
        
        for s in schemes:
            w = get_weighter(s).fit(X_ref)
            evaluator = BiEdgeTrustEvaluator(weights=w, params={"rho": 0.5, "alpha": 1.0})
            res = evaluator.evaluate_flows(X_te_norm, q_te, baseline_trust=0.5)
            
            oof_preds[s][test_mask] = res["predicted_attack"]
            oof_scores[s][test_mask] = res["attack_scores"]
            
        print(f"  Fold {fold+1}/{n_folds} completed in {time.time() - t_f:.1f}s.")
        
    print(f"Out-of-fold prediction generated in {time.time() - t0:.1f}s.")
    
    # Pre-aggregate confusion matrix components per file for instant bootstrap
    print("Pre-aggregating per-file statistics for 169 capture files...")
    file_cm = {s: {} for s in schemes}
    for fid in unique_files:
        mask = (file_idx_full == fid)
        y_f = y_full[mask]
        for s in schemes:
            p_f = oof_preds[s][mask]
            cm = confusion_matrix(y_f, p_f, labels=[0, 1])
            tn, fp, fn, tp = cm.ravel()
            file_cm[s][fid] = (tn, fp, fn, tp)
            
    # Also evaluate headline metrics on full pooled dataset
    print("\nPooled Headline Metrics:")
    for s in schemes:
        cm_tot = confusion_matrix(y_full, oof_preds[s], labels=[0, 1])
        tn, fp, fn, tp = cm_tot.ravel()
        spec = tn / (tn + fp)
        rec = tp / (tp + fn)
        bal = (spec + rec) / 2.0
        f1 = f1_score(y_full, oof_preds[s], zero_division=0)
        mcc = matthews_corrcoef(y_full, oof_preds[s])
        auc_val = float(roc_auc_score(y_full, oof_scores[s]))
        print(f"  {s.upper()}: Spec={spec:.4f}, Rec={rec:.4f}, BalAcc={bal:.4f}, F1={f1:.4f}, MCC={mcc:.4f}, AUC={auc_val:.4f}")
        
    # Run capture-file clustered bootstrap (B=2000)
    print("\nRunning capture-file clustered bootstrap (B=2000)...")
    B = 2000
    rng_b = np.random.default_rng(2026)
    
    boot_stats = {s: {"bal_acc": [], "spec": [], "rec": [], "f1": [], "mcc": []} for s in schemes}
    
    for b in range(B):
        sampled_fids = rng_b.choice(unique_files, size=n_files, replace=True)
        for s in schemes:
            tn_b = sum(file_cm[s][fid][0] for fid in sampled_fids)
            fp_b = sum(file_cm[s][fid][1] for fid in sampled_fids)
            fn_b = sum(file_cm[s][fid][2] for fid in sampled_fids)
            tp_b = sum(file_cm[s][fid][3] for fid in sampled_fids)
            
            spec_b = tn_b / max(1, tn_b + fp_b)
            rec_b = tp_b / max(1, tp_b + fn_b)
            bal_b = (spec_b + rec_b) / 2.0
            f1_b = (2.0 * tp_b) / max(1.0, 2.0 * tp_b + fp_b + fn_b)
            
            num_mcc = (tp_b * tn_b) - (fp_b * fn_b)
            den_mcc = np.sqrt(float(tp_b + fp_b) * float(tp_b + fn_b) * float(tn_b + fp_b) * float(tn_b + fn_b))
            mcc_b = float(num_mcc / den_mcc) if den_mcc > 0 else 0.0
            
            boot_stats[s]["bal_acc"].append(bal_b)
            boot_stats[s]["spec"].append(spec_b)
            boot_stats[s]["rec"].append(rec_b)
            boot_stats[s]["f1"].append(f1_b)
            boot_stats[s]["mcc"].append(mcc_b)
            
    records_out = []
    for s in schemes:
        for m_key, m_name in [
            ("bal_acc", "balanced_accuracy"),
            ("spec", "specificity"),
            ("rec", "recall"),
            ("f1", "f1"),
            ("mcc", "mcc"),
        ]:
            arr = np.array(boot_stats[s][m_key])
            m_val = float(np.mean(arr))
            sd_val = float(np.std(arr))
            ci_lo = float(np.percentile(arr, 2.5))
            ci_hi = float(np.percentile(arr, 97.5))
            hw = (ci_hi - ci_lo) / 2.0
            records_out.append({
                "scheme": s,
                "metric": m_name,
                "bootstrap_mean": m_val,
                "bootstrap_sd": sd_val,
                "ci95_low": ci_lo,
                "ci95_high": ci_hi,
                "ci95_half_width": hw,
                "cluster_unit": "capture_file",
                "n_clusters": n_files,
                "iterations": B,
            })
            
    df_out = pd.DataFrame(records_out)
    out_path = os.path.join(raw_dir, "task4_file_clustered_bootstrap.csv")
    df_out.to_csv(out_path, index=False)
    print(f"\nSaved {out_path} ({len(df_out)} rows).")
    print(df_out[["scheme", "metric", "bootstrap_mean", "ci95_low", "ci95_high", "ci95_half_width"]])

if __name__ == "__main__":
    run_task4_bootstrap()
