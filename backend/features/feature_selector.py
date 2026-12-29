import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
import logging

logger = logging.getLogger(__name__)

class FeatureSelector:
    """Validates features, analyzes correlations, and performs preliminary ranking."""
    
    def __init__(self):
        self.stats = {}
        
    def validate_features(self, df: pd.DataFrame) -> dict:
        logger.info("Validating features...")
        report = {}
        
        # Check NaNs
        nans = df.isnull().sum()
        report['nans'] = nans[nans > 0].to_dict()
        
        # Check Infinites
        numeric_df = df.select_dtypes(include=[np.number])
        infs = np.isinf(numeric_df).sum()
        report['infinities'] = infs[infs > 0].to_dict()
        
        # Check Constants
        constants = [col for col in df.columns if df[col].nunique() <= 1]
        report['constants'] = constants
        
        self.stats['validation'] = report
        return report
        
    def remove_highly_correlated(self, df: pd.DataFrame, threshold: float = 0.98) -> pd.DataFrame:
        logger.info("Analyzing multicollinearity...")
        numeric_df = df.select_dtypes(include=[np.number])
        
        if numeric_df.empty:
            return df
            
        corr_matrix = numeric_df.corr().abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
        
        to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
        
        if to_drop:
            logger.info(f"Dropping {len(to_drop)} highly correlated features (> {threshold}): {to_drop}")
            self.stats['dropped_correlated'] = to_drop
            df = df.drop(columns=to_drop)
            
        return df
        
    def rank_features(self, X: pd.DataFrame, y: pd.Series) -> dict:
        logger.info("Performing preliminary feature ranking...")
        ranking = {}
        
        # Drop non-numeric for ranking
        X_num = X.select_dtypes(include=[np.number]).fillna(0)
        
        # Random Forest Importance
        rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
        rf.fit(X_num, y)
        
        rf_imp = pd.Series(rf.feature_importances_, index=X_num.columns).sort_values(ascending=False)
        ranking['random_forest_top_10'] = rf_imp.head(10).to_dict()
        
        # Mutual Information
        mi = mutual_info_classif(X_num, y, random_state=42)
        mi_imp = pd.Series(mi, index=X_num.columns).sort_values(ascending=False)
        ranking['mutual_information_top_10'] = mi_imp.head(10).to_dict()
        
        self.stats['ranking'] = ranking
        return ranking

    def get_report(self) -> dict:
        return self.stats
