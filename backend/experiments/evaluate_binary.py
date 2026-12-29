import os
import sys
import json
import logging
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.ensemble_model.data_loader import EnsembleDataLoader

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

def map_to_binary(probas, targets):
    """
    Original mapping:
    0 = fake_follower
    1 = genuine_user
    2 = social_spambot
    3 = traditional_spambot
    
    Binary Mapping:
    0 = genuine_user (Index 1)
    1 = BOT (Indices 0, 2, 3)
    """
    # Binary targets: 0 if genuine, 1 if bot
    y_true = np.where(targets == 1, 0, 1)
    
    # Binary probabilities: P(Bot) = P(0) + P(2) + P(3)
    y_prob_bot = probas[:, 0] + probas[:, 2] + probas[:, 3]
    
    # Map predictions via argmax to preserve scale-invariance of the ensemble
    y_pred_multi = np.argmax(probas, axis=1)
    y_pred = np.where(y_pred_multi == 1, 0, 1)
    
    return y_true, y_prob_bot, y_pred

def calculate_metrics(y_true, y_prob, y_pred, name):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_prob)
    
    logger.info(f"--- {name} Binary Metrics ---")
    logger.info(f"Accuracy:  {acc:.4f}")
    logger.info(f"Precision: {prec:.4f}")
    logger.info(f"Recall:    {rec:.4f}")
    logger.info(f"F1 Score:  {f1:.4f}")
    logger.info(f"ROC-AUC:   {auc:.4f}")
    
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": auc
    }

def plot_confusion_matrix(y_true, y_pred, title, output_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Genuine', 'Bot'], yticklabels=['Genuine', 'Bot'])
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    output_dir = os.path.join(base_dir, 'experiments', 'binary_evaluation')
    
    logger.info("Loading Test Probabilities...")
    loader = EnsembleDataLoader(base_dir)
    test_cb, test_bert, test_gnn, test_targets = loader.load_probas(split='test')
    
    # Handle missing BERT/GNN for safety
    if test_bert is None: test_bert = np.zeros_like(test_cb)
    elif test_bert.shape[1] < test_cb.shape[1]: test_bert = np.insert(test_bert, 2, 0, axis=1)
    if test_gnn is None: test_gnn = np.zeros_like(test_cb)
        
    # Load optimal ensemble weights
    weights_path = os.path.join(base_dir, 'models', 'ensemble_model', 'checkpoints', 'ensemble_weights.npy')
    if os.path.exists(weights_path):
        weights = np.load(weights_path)
    else:
        logger.warning("Ensemble weights not found. Using defaults.")
        weights = np.array([0.70, 0.20, 0.10])
        
    # Normalize weights
    w_sum = np.sum(weights) + 1e-9
    w_cb, w_bert, w_gnn = weights[0]/w_sum, weights[1]/w_sum, weights[2]/w_sum
    
    test_ensemble = w_cb * test_cb + w_bert * test_bert + w_gnn * test_gnn
    
    # Map CatBoost
    cb_true, cb_prob, cb_pred = map_to_binary(test_cb, test_targets)
    cb_metrics = calculate_metrics(cb_true, cb_prob, cb_pred, "CatBoost")
    
    # Map Ensemble
    ens_true, ens_prob, ens_pred = map_to_binary(test_ensemble, test_targets)
    ens_metrics = calculate_metrics(ens_true, ens_prob, ens_pred, "Meta-Ensemble")
    
    # Save Metrics
    metrics_report = {
        "catboost_binary": cb_metrics,
        "ensemble_binary": ens_metrics
    }
    
    with open(os.path.join(output_dir, 'binary_metrics.json'), 'w') as f:
        json.dump(metrics_report, f, indent=4)
        
    # Plot Confusion Matrices
    plot_confusion_matrix(cb_true, cb_pred, "CatBoost Binary Confusion Matrix", os.path.join(output_dir, 'catboost_binary_cm.png'))
    plot_confusion_matrix(ens_true, ens_pred, "Ensemble Binary Confusion Matrix", os.path.join(output_dir, 'ensemble_binary_cm.png'))
    
    logger.info("Binary Evaluation Complete. Artifacts saved.")

if __name__ == "__main__":
    main()
