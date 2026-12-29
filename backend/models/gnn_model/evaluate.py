import os
import json
import logging
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, 
                             roc_auc_score, confusion_matrix, roc_curve, auc)
from sklearn.preprocessing import label_binarize

logger = logging.getLogger(__name__)

class GNNEvaluator:
    
    @staticmethod
    def evaluate(y_true, probas, class_names, output_dir):
        logger.info("Evaluating GNN model...")
        os.makedirs(output_dir, exist_ok=True)
        
        preds = np.argmax(probas, axis=1)
        
        # 1. Basic Metrics
        acc = accuracy_score(y_true, preds)
        precision, recall, f1, support = precision_recall_fscore_support(y_true, preds, zero_division=0)
        macro_prec, macro_rec, macro_f1, _ = precision_recall_fscore_support(y_true, preds, average='macro', zero_division=0)
        
        metrics = {
            'accuracy': float(acc),
            'macro_precision': float(macro_prec),
            'macro_recall': float(macro_rec),
            'macro_f1': float(macro_f1)
        }
        
        metrics['per_class'] = {}
        for i, name in enumerate(class_names):
            if i < len(precision):
                metrics['per_class'][name] = {
                    'precision': float(precision[i]),
                    'recall': float(recall[i]),
                    'f1': float(f1[i]),
                    'support': int(support[i]) if support is not None else 0
                }
                
        # 2. Confusion Matrix
        cm = confusion_matrix(y_true, preds)
        metrics['confusion_matrix'] = cm.tolist()
        
        plt.figure(figsize=(10, 8))
        plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Oranges)
        plt.title('GNN Confusion Matrix')
        plt.colorbar()
        tick_marks = np.arange(len(class_names))
        plt.xticks(tick_marks, class_names, rotation=45)
        plt.yticks(tick_marks, class_names)
        plt.ylabel('True label')
        plt.xlabel('Predicted label')
        
        thresh = cm.max() / 2.
        for i, j in np.ndindex(cm.shape):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")
                     
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, 'gnn_confusion_matrix.png'))
        plt.close()
        
        # 3. ROC-AUC One-vs-Rest
        if len(np.unique(y_true)) > 1:
            try:
                y_val_bin = label_binarize(y_true, classes=np.arange(len(class_names)))
                roc_auc_dict = {}
                plt.figure(figsize=(10, 8))
                for i, name in enumerate(class_names):
                    if i < probas.shape[1] and y_val_bin[:, i].sum() > 0:
                        fpr, tpr, _ = roc_curve(y_val_bin[:, i], probas[:, i])
                        roc_auc_val = auc(fpr, tpr)
                        roc_auc_dict[name] = float(roc_auc_val)
                        plt.plot(fpr, tpr, lw=2, label=f'{name} (AUC = {roc_auc_val:.3f})')
                        
                plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('False Positive Rate')
                plt.ylabel('True Positive Rate')
                plt.title('GNN One-vs-Rest ROC')
                plt.legend(loc="lower right")
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, 'gnn_roc_curves.png'))
                plt.close()
                
                metrics['roc_auc'] = roc_auc_dict
                metrics['macro_roc_auc'] = float(roc_auc_score(y_true, probas, multi_class='ovr', average='macro'))
            except ValueError as e:
                logger.warning(f"ROC-AUC failed (likely due to single class in batch): {e}")
                
        with open(os.path.join(output_dir, 'gnn_evaluation_metrics.json'), 'w') as f:
            json.dump(metrics, f, indent=4)
            
        logger.info(f"GNN Evaluation complete. Macro F1: {metrics['macro_f1']:.4f}")
        return metrics
