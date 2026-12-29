import os
import sys
import json

# Add backend directory to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from services.calibration_service import calibrate_prediction

def run_calibration_validation(output_path="backend/experiments/accuracy_optimization/calibration_validation.json"):
    print("Running Calibration Validation...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Test cases representing different scenarios
    test_cases = [
        {
            "prediction": "fake_follower",
            "confidence": 0.75,
            "profile": {"username": "elonmusk", "verified": True, "followers_count": 180000000},
            "feature_row": {"engagement_ratio": 0.02}
        },
        {
            "prediction": "social_spambot",
            "confidence": 0.90,
            "profile": {"username": "normal_user", "verified": False, "followers_count": 500},
            "feature_row": {"engagement_ratio": 0.01}
        },
        {
            "prediction": "genuine_user",
            "confidence": 0.95,
            "profile": {"username": "nasa", "verified": True, "followers_count": 70000000},
            "feature_row": {"engagement_ratio": 0.015}
        }
    ]
    
    results = []
    validation_passed = True
    errors = []
    
    for tc in test_cases:
        pred = tc["prediction"]
        conf = tc["confidence"]
        prof = tc["profile"]
        feat = tc["feature_row"]
        
        cal_res = calibrate_prediction(pred, conf, prof, feat)
        
        # Check raw outputs are untouched
        raw_pred_untouched = cal_res["raw_prediction"] == pred
        raw_conf_untouched = abs(cal_res["raw_confidence"] - conf) < 1e-9
        
        case_passed = raw_pred_untouched and raw_conf_untouched
        if not case_passed:
            validation_passed = False
            errors.append(f"Mismatched raw values for case: {tc}. Got: {cal_res}")
            
        results.append({
            "test_case": tc,
            "calibration_output": cal_res,
            "raw_prediction_untouched": raw_pred_untouched,
            "raw_confidence_untouched": raw_conf_untouched,
            "passed": case_passed
        })
        
    report = {
        "validation_passed": validation_passed,
        "errors": errors,
        "test_cases_run": len(test_cases),
        "results": results
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
        
    print(f"Calibration validation report exported to {output_path}. Status: {'PASS' if validation_passed else 'FAIL'}")
    
    if not validation_passed:
        raise ValueError(f"Calibration validation failed: raw values modified! Errors: {errors}")
        
    return report

if __name__ == "__main__":
    run_calibration_validation()
