import pandas as pd
import logging

logger = logging.getLogger(__name__)

class BalancingAnalyzer:
    """Analyzes class imbalance without applying destructive sampling yet."""
    
    def __init__(self):
        self.stats = {}
        
    def analyze(self, df: pd.DataFrame, target_col: str = 'account_type') -> dict:
        logger.info("Starting Class Balance Analysis...")
        
        if target_col not in df.columns:
            logger.error(f"Target column '{target_col}' missing.")
            return {}
            
        counts = df[target_col].value_counts()
        total = len(df)
        
        balance_report = {}
        for cls, count in counts.items():
            percentage = (count / total) * 100
            balance_report[cls] = {
                'count': int(count),
                'percentage': float(percentage)
            }
            
        self.stats['class_distribution'] = balance_report
        self.stats['total_samples'] = total
        
        logger.info("Class Balance Analysis Completed.")
        return self.stats

    def get_report(self) -> dict:
        return self.stats
