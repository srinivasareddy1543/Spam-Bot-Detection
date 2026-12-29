import os
import sys
import json

# Add backend directory to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from services.calibration_service import calibrate_prediction

def run_calibration_check(output_path="backend/experiments/accuracy_optimization/calibration_integrity_report.json"):
    print("Verifying Calibration Layer integrity...")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Test cases:
    # 1. Non-verified account
    profile_1 = {"username": "user1", "verified": False, "followers_count": 100}
    feats_1 = {"engagement_ratio": 0.01}
    
    # Let's test with a high-confidence bot flag
    res_1 = calibrate_prediction("fake_follower", 0.85, profile_1, feats_1)
    
    # 2. Whitelisted account
    profile_2 = {"username": "elonmusk", "verified": True, "followers_count": 178000000}
    feats_2 = {"engagement_ratio": 0.01}
    res_2 = calibrate_prediction("traditional_spambot", 0.75, profile_2, feats_2)
    
    # 3. Verified account under threshold
    profile_3 = {"username": "some_verified", "verified": True, "followers_count": 50000}
    feats_3 = {"engagement_ratio": 0.001}
    res_3 = calibrate_prediction("fake_follower", 0.65, profile_3, feats_3)
    
    # Validation checks
    issues = []
    
    def check_preservation(raw_pred, raw_conf, result, label):
        case_issues = []
        if result.get("raw_prediction") != raw_pred:
            case_issues.append(f"raw_prediction modified: expected {raw_pred}, found {result.get('raw_prediction')}")
        if result.get("raw_confidence") != raw_conf:
            case_issues.append(f"raw_confidence modified: expected {raw_conf}, found {result.get('raw_confidence')}")
            
        allowed_keys = {"raw_prediction", "raw_confidence", "calibrated_display_label", "display_confidence", "analyst_review_status", "risk_level"}
        extra_keys = set(result.keys()) - allowed_keys
        # We allow standard helper keys but highlight anything else
        
        return case_issues

    issues.extend(check_preservation("fake_follower", 0.85, res_1, "Case 1"))
    issues.extend(check_preservation("traditional_spambot", 0.75, res_2, "Case 2"))
    issues.extend(check_preservation("fake_follower", 0.65, res_3, "Case 3"))
    
    # Ensure raw values did not change
    success = len(issues) == 0
    
    report = {
        "success": success,
        "flagged_issues": issues,
        "test_cases": {
            "case_1_non_verified": res_1,
            "case_2_whitelisted": res_2,
            "case_3_verified_under_threshold": res_3
        },
        "status": "PASS" if success else "FAIL"
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)
        
    print(f"Calibration integrity report exported to {output_path}")
    return report

if __name__ == "__main__":
    run_calibration_check()
