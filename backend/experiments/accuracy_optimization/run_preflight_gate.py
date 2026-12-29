import os
import sys
import json
import pandas as pd

# Add backend directory to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from experiments.accuracy_optimization.data_integrity_audit import run_integrity_audit
from experiments.accuracy_optimization.feature_schema_validator import run_schema_validation
from experiments.accuracy_optimization.label_quality_audit import run_label_quality_audit
from experiments.accuracy_optimization.platform_separation_analysis import run_platform_analysis
from experiments.accuracy_optimization.calibration_validation import run_calibration_validation
from experiments.accuracy_optimization.production_false_positive_report import run_false_positive_audit

def main():
    print("=" * 80)
    print("PHASE D.11 — RUNNING PRE-FLIGHT VALIDATION GATE")
    print("=" * 80)
    
    # 1. Run all audits
    try:
        integrity_report = run_integrity_audit()
        schema_report = run_schema_validation()
        label_report = run_label_quality_audit()
        platform_report = run_platform_analysis()
        calibration_report = run_calibration_validation()
        false_positive_report = run_false_positive_audit()
    except Exception as e:
        print(f"\nCRITICAL: One of the pre-flight checks crashed with an error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
        
    # 2. Evaluate conditions
    failed_checks = []
    
    # A. Dataset integrity (no leakage)
    no_leakage = not integrity_report.get("leakage_detected", True)
    if not no_leakage:
        failed_checks.append("Dataset Integrity: Data leakage detected between splits.")
        
    # B. Feature schema validation (no schema mismatch)
    no_schema_mismatch = schema_report.get("success", False)
    if not no_schema_mismatch:
        failed_checks.append(f"Feature Schema Validation: Schema mismatch detected. Mismatches: {schema_report.get('mismatches')}")
        
    # C. Label quality (label noise < 5%)
    label_noise = label_report.get("estimated_label_noise_pct", 100.0)
    label_noise_valid = label_noise < 5.0
    if not label_noise_valid:
        failed_checks.append(f"Label Quality: Estimated label noise {label_noise:.2f}% is >= 5%.")
        
    # E. Calibration validation (calibration valid)
    calibration_valid = calibration_report.get("validation_passed", False)
    if not calibration_valid:
        failed_checks.append(f"Calibration Validation: Calibration layer modified raw outputs. Errors: {calibration_report.get('errors')}")
        
    # F. Benchmark validation (benchmark valid)
    benchmark_path = "backend/experiments/real_world_validation/benchmark_dataset.csv"
    benchmark_valid = False
    if os.path.exists(benchmark_path):
        try:
            df_bench = pd.read_csv(benchmark_path)
            if len(df_bench) == 300:
                benchmark_valid = True
            else:
                failed_checks.append(f"Benchmark Validation: Benchmark dataset contains {len(df_bench)} accounts, expected 300.")
        except Exception as e:
            failed_checks.append(f"Benchmark Validation: Could not load benchmark CSV: {e}")
    else:
        failed_checks.append("Benchmark Validation: Benchmark CSV not found.")
        
    # 3. Final Gate Decision
    gate_passed = len(failed_checks) == 0
    gate_status = "PASS" if gate_passed else "FAIL"
    
    gate_report = {
        "gate_passed": gate_passed,
        "status": gate_status,
        "failed_checks": failed_checks,
        "timestamp": pd.Timestamp.now().isoformat(),
        "checkpoints": {
            "dataset_integrity_passed": no_leakage,
            "feature_schema_passed": no_schema_mismatch,
            "label_quality_passed": label_noise_valid,
            "calibration_valid": calibration_valid,
            "benchmark_valid": benchmark_valid
        }
    }
    
    output_path = "backend/experiments/accuracy_optimization/preflight_gate_report.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(gate_report, f, indent=4)
        
    print("\n" + "=" * 40)
    print("PRE-FLIGHT STATUS")
    print(gate_status)
    print("=" * 40)
    if failed_checks:
        print("Failed Checks:")
        for fc in failed_checks:
            print(f"- {fc}")
    else:
        print("All checks passed successfully.")
    print("=" * 40 + "\n")
    
    if not gate_passed:
        sys.exit(1)
    else:
        sys.exit(0)

if __name__ == "__main__":
    main()
