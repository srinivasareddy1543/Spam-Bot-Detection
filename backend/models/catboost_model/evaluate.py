import os
import json
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, 
                             roc_auc_score, confusion_matrix, classification_report,
                             roc_curve, auc, brier_score_loss)
from sklearn.calibration import calibration_curve
from sklearn.preprocessing import label_binarize

logger = logging.getLogger(__name__)

class ModelEvaluator:
    
    @staticmethod
    def evaluate(model, X_val, y_val, class_names, output_dir):
        logger.info("Evaluating model...")
        os.makedirs(output_dir, exist_ok=True)
        
        preds = model.predict(X_val).flatten()
        probas = model.predict_proba(X_val)
        
        # 1. Basic Metrics
        acc = accuracy_score(y_val, preds)
        precision, recall, f1, support = precision_recall_fscore_support(y_val, preds)
        macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(y_val, preds, average='macro')
        
        metrics = {
            'accuracy': float(acc),
            'macro_precision': float(macro_prec),
            'macro_recall': float(macro_rec),
            'macro_f1': float(macro_f1)
        }
        
        # Per class metrics
        metrics['per_class'] = {}
        for i, name in enumerate(class_names):
            if i < len(precision):
                metrics['per_class'][name] = {
                    'precision': float(precision[i]),
                    'recall': float(recall[i]),
                    'f1': float(f1[i]),
                    'support': int(support[i])
                }
                
        # 2. Confusion Matrix
        cm = confusion_matrix(y_val, preds)
        metrics['confusion_matrix'] = cm.tolist()
        
        plt.figure(figsize=(10, 8))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
        plt.title('Confusion Matrix')
        plt.colorbar()
        tick_marks = np.arange(len(class_names))
        plt.xticks(tick_marks, class_names, rotation=45)
        plt.yticks(tick_marks, class_names)
        plt.ylabel('True label')
        plt.xlabel('Predicted label')
        
        # Add text in cells
        thresh = cm.max() / 2.
        for i, j in np.ndindex(cm.shape):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")
                     
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'))
        plt.close()
        
        # 3. ROC-AUC One-vs-Rest
        y_val_bin = label_binarize(y_val, classes=np.arange(len(class_names)))
        if y_val_bin.shape[1] == 1:
            # Handle binary case just in case
            y_val_bin = np.hstack((1 - y_val_bin, y_val_bin))
            
        roc_auc_dict = {}
        plt.figure(figsize=(10, 8))
        for i, name in enumerate(class_names):
            if i < probas.shape[1]:
                fpr, tpr, _ = roc_curve(y_val_bin[:, i], probas[:, i])
                roc_auc = auc(fpr, tpr)
                roc_auc_dict[name] = float(roc_auc)
                plt.plot(fpr, tpr, lw=2, label=f'ROC curve {name} (area = {roc_auc:.3f})')
                
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('One-vs-Rest ROC')
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'roc_curves.png'))
        plt.close()
        
        metrics['roc_auc'] = roc_auc_dict
        try:
            metrics['macro_roc_auc'] = float(roc_auc_score(y_val, probas, multi_class='ovr', average='macro'))
        except ValueError:
            metrics['macro_roc_auc'] = np.mean(list(roc_auc_dict.values()))
            
        # 4. Calibration Curve
        plt.figure(figsize=(10, 8))
        for i, name in enumerate(class_names):
            if i < probas.shape[1]:
                prob_true, prob_pred = calibration_curve(y_val_bin[:, i], probas[:, i], n_bins=10)
                plt.plot(prob_pred, prob_true, marker='o', linewidth=1, label=f'{name}')
                
        plt.plot([0, 1], [0, 1], linestyle='--', color='black', label='Perfectly calibrated')
        plt.ylabel('Fraction of positives')
        plt.xlabel('Mean predicted value')
        plt.title('Calibration plots (reliability curve)')
        plt.legend(loc="best")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'calibration_curves.png'))
        plt.close()
        
        # 5. Misclassification Analysis (Hardest Class)
        # Find the class with lowest F1
        f1_scores = [metrics['per_class'][c]['f1'] for c in class_names if c in metrics['per_class']]
        if f1_scores:
            min_f1_idx = np.argmin(f1_scores)
            hardest_class = class_names[min_f1_idx]
            metrics['hardest_class_to_predict'] = hardest_class
            
        with open(os.path.join(output_dir, 'evaluation_metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=4)
            
        logger.info(f"Evaluation complete. Macro F1: {metrics['macro_f1']:.4f}")
        return metrics
