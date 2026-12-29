import logging

logger = logging.getLogger(__name__)

class ExplanationFormatter:
    
    @staticmethod
    def calculate_risk_level(class_name, confidence):
        if class_name == "genuine_user":
            return "Low Risk"
        elif class_name == "fake_follower":
            if confidence > 0.85: return "High Risk"
            return "Medium Risk"
        elif class_name in ["social_spambot", "traditional_spambot"]:
            if confidence > 0.90: return "Critical Bot Activity"
            return "High Risk"
        return "Unknown"
        
    @staticmethod
    def format_behavioral_summary(class_name, top_factors):
        if class_name == "genuine_user":
            return "This account demonstrates organic interaction patterns consistent with a genuine user."
            
        summary = f"This account was classified as a {class_name.replace('_', ' ')} because of:\n"
        
        # Translate technical feature names to human readable
        feature_map = {
            "account_age_days": "suspicious account age",
            "favorites_per_day": "anomalous favoriting velocity",
            "follower_following_ratio": "highly skewed follower/following imbalance",
            "tweets_per_day": "synthetic tweet amplification behavior",
            "activity_score": "coordinated interaction patterns",
            "url_ratio": "excessive external link spamming"
        }
        
        for factor in top_factors:
            feat = factor['feature']
            human_readable = feature_map.get(feat, feat.replace('_', ' '))
            summary += f"- {human_readable}\n"
            
        return summary
        
    @staticmethod
    def create_dashboard_json(user_id, class_name, confidence, ensemble_contrib, shap_factors):
        risk_level = ExplanationFormatter.calculate_risk_level(class_name, confidence)
        summary = ExplanationFormatter.format_behavioral_summary(class_name, shap_factors)
        
        desc = (f"Prediction driven {ensemble_contrib['behavioral_catboost_pct']}% by behavioral anomalies, "
                f"{ensemble_contrib['semantic_bert_pct']}% by spam language, "
                f"{ensemble_contrib['structural_gnn_pct']}% by graph patterns.")
                
        return {
            "user_id": user_id,
            "prediction": class_name,
            "confidence": f"{confidence * 100:.2f}%",
            "risk_level": risk_level,
            "model_contributions": ensemble_contrib,
            "ensemble_narrative": desc,
            "top_factors": shap_factors,
            "behavioral_summary": summary
        }
