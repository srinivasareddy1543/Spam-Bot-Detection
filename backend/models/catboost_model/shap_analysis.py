import os
import shap
import logging
import numpy as np
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

class ShapAnalyzer:
    
    @staticmethod
    def analyze(model, X_train, X_val, feature_names, class_names, output_dir):
        logger.info("Starting SHAP analysis...")
        os.makedirs(output_dir, exist_ok=True)
        
        try:
            from catboost import Pool
            # Subsample for speed if validation set is too large
            if len(X_val) > 2000:
                idx = np.random.choice(len(X_val), 2000, replace=False)
                X_sample = X_val.iloc[idx] if hasattr(X_val, 'iloc') else X_val[idx]
            else:
                X_sample = X_val
                
            pool = Pool(X_sample)
            shap_values = model.get_feature_importance(pool, type='ShapValues')
            
            # CatBoost MultiClass ShapValues shape: (samples, features + 1, classes)
            # The last feature is the expected value (base value).
            # We need to slice it to (samples, features, classes) and then list of arrays.
            if len(shap_values.shape) == 3:
                # Shape: (samples, features + 1, classes)
                shap_values_list = [shap_values[:, :-1, i] for i in range(shap_values.shape[2])]
            else:
                shap_values_list = shap_values[:, :-1]
            
            # SHAP Summary Plot
            plt.figure(figsize=(12, 10))
            if isinstance(shap_values_list, list): # Multi-class returns a list of shap values
                shap.summary_plot(shap_values_list, X_sample, feature_names=feature_names, class_names=class_names, show=False)
            else:
                shap.summary_plot(shap_values_list, X_sample, feature_names=feature_names, show=False)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'shap_summary_plot.png'))
            plt.close()
            
            # Bar plot for global feature importance
            plt.figure(figsize=(12, 10))
            if isinstance(shap_values_list, list):
                shap.summary_plot(shap_values_list, X_sample, feature_names=feature_names, class_names=class_names, plot_type="bar", show=False)
            else:
                shap.summary_plot(shap_values_list, X_sample, feature_names=feature_names, plot_type="bar", show=False)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, 'shap_feature_importance.png'))
            plt.close()
            
            logger.info("SHAP analysis completed successfully.")
            
        except Exception as e:
            logger.error(f"Error during SHAP analysis: {e}")
