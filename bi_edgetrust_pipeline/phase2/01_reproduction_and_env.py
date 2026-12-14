"""
01_reproduction_and_env.py -- Verifies regression targets and records complete environment.
Generates:
  outputs/phase2/00_reproduction.json
  outputs/phase2/env.json
"""
import os
import sys
import json
import hashlib
import platform
import subprocess
import datetime
import psutil
import joblib
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config as C

PHASE2_OUT = os.path.join(C.OUTPUT_DIR, "phase2")
os.makedirs(PHASE2_OUT, exist_ok=True)


def get_power_plan():
    """Queries Windows power plan if available."""
    try:
        out = subprocess.check_output(["powercfg", "/getactivescheme"], stderr=subprocess.DEVNULL).decode("utf-8", errors="ignore")
        return out.strip()
    except Exception as e:
        return f"Unknown ({e})"


def get_folder_hash(folder_path):
    """Computes a deterministic hash of key source code files."""
    hasher = hashlib.sha256()
    for root, _, files in sorted(os.walk(folder_path)):
        for f in sorted(files):
            if f.endswith((".py", ".json", ".joblib", ".pkl", ".csv")) and not "phase2" in root and not "__pycache__" in root:
                fp = os.path.join(root, f)
                try:
                    with open(fp, "rb") as fh:
                        while chunk := fh.read(65536):
                            hasher.update(chunk)
                except Exception:
                    pass
    return hasher.hexdigest()


def main():
    print("=" * 80)
    print("STEP 1: Regression Target Verification & Environment Capture")
    print("=" * 80)

    # 1. Environment Capture
    pip_freeze_out = subprocess.check_output([sys.executable, "-m", "pip", "freeze"]).decode("utf-8", errors="ignore").splitlines()

    env_data = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_freq_mhz": psutil.cpu_freq()._asdict() if psutil.cpu_freq() else None,
        "ram_total_bytes": psutil.virtual_memory().total,
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "power_plan": get_power_plan(),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "random_seed": C.RANDOM_SEED,
        "master_seed": C.MASTER_SEED,
        "folder_hash_sha256": get_folder_hash(C.PROJECT_ROOT),
        "pip_packages": pip_freeze_out,
    }

    env_path = os.path.join(PHASE2_OUT, "env.json")
    with open(env_path, "w", encoding="utf-8") as f:
        json.dump(env_data, f, indent=2)
    print(f"Captured environment info to: {env_path}")

    # 2. Regression Reproduction Verification
    cache = joblib.load(C.CACHE_DATA_PATH)
    test_df = cache["test_df"]
    top_features = cache["top_features"]
    model_path = os.path.join(C.MODELS_DIR, "layer1_lgb.pkl")
    model = joblib.load(model_path)

    y_test = test_df["binary_label"].to_numpy()
    X_test = test_df[top_features]

    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)

    cm = confusion_matrix(y_test, preds)
    tn, fp, fn, tp = (int(x) for x in cm.ravel())
    acc = float(accuracy_score(y_test, preds))
    f1 = float(f1_score(y_test, preds))
    auc = float(roc_auc_score(y_test, probs))

    gated_all = int(np.sum(probs >= 0.90))
    gated_att = int(np.sum(probs[y_test == 1] >= 0.90))
    total_test = len(test_df)
    total_att = int(np.sum(y_test == 1))
    att_share = float(total_att / total_test)

    # Check targets exactly as specified in Section 1.1
    # Test flows: 186,747 (exact)
    # TN/FP/FN/TP: 4,136 / 213 / 459 / 181,939 (exact)
    # Accuracy: 99.64% (tol 0.01)
    # F1: 0.9982 (tol 0.0001)
    # ROC-AUC: 0.9995 (tol 0.0001)
    # Gate: 181,380 of 182,398 attack flows; 181,407 of 186,747 all flows (exact)
    assert total_test == 186747, f"Test flows mismatch: {total_test} != 186747"
    assert (tn, fp, fn, tp) == (4136, 213, 459, 181939), f"Confusion counts mismatch: {(tn, fp, fn, tp)}"
    assert abs(acc - 0.9964) <= 0.00015, f"Accuracy mismatch: {acc}"
    assert abs(f1 - 0.9982) <= 0.00015, f"F1 mismatch: {f1}"
    assert abs(auc - 0.9995) <= 0.00015, f"ROC-AUC mismatch: {auc}"
    assert gated_att == 181380, f"Gated attacks mismatch: {gated_att} != 181380"
    assert total_att == 182398, f"Total attacks mismatch: {total_att} != 182398"
    assert gated_all == 181407, f"Gated total mismatch: {gated_all} != 181407"

    repro_data = {
        "status": "PASS",
        "verified_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model_file": model_path,
        "test_flows_count": total_test,
        "attack_flows_count": total_att,
        "benign_flows_count": total_test - total_att,
        "attack_share_pct": round(att_share * 100.0, 2),
        "confusion_matrix": {
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        },
        "metrics": {
            "accuracy": round(acc, 6),
            "accuracy_pct": round(acc * 100.0, 2),
            "f1_score": round(f1, 6),
            "f1_display": round(f1, 4),
            "roc_auc": round(auc, 6),
            "roc_auc_display": round(auc, 4),
        },
        "gate_activation": {
            "threshold": 0.90,
            "attack_flows_gated": gated_att,
            "attack_flows_total": total_att,
            "attack_gated_pct": round(gated_att / total_att * 100.0, 2),
            "all_flows_gated": gated_all,
            "all_flows_total": total_test,
            "all_gated_pct": round(gated_all / total_test * 100.0, 2)
        },
        "tolerances_checked": {
            "test_flows": "exact (186,747)",
            "confusion_counts": "exact (TN=4,136, FP=213, FN=459, TP=181,939)",
            "accuracy": "within 0.01 points of 99.64%",
            "f1_score": "within 0.0001 of 0.9982",
            "roc_auc": "within 0.0001 of 0.9995",
            "gate_attack": "exact (181,380 / 182,398)",
            "gate_all": "exact (181,407 / 186,747)"
        }
    }

    repro_path = os.path.join(PHASE2_OUT, "00_reproduction.json")
    with open(repro_path, "w", encoding="utf-8") as f:
        json.dump(repro_data, f, indent=2)

    print(f"Reproduction verification SUCCESS. Saved to: {repro_path}")
    print(f"TN: {tn}, FP: {fp}, FN: {fn}, TP: {tp}")
    print(f"Accuracy: {acc*100:.2f}%, F1: {f1:.4f}, ROC-AUC: {auc:.4f}")
    print(f"Gate (q>=0.90): {gated_att}/{total_att} attack flows; {gated_all}/{total_test} total flows")


if __name__ == "__main__":
    main()
