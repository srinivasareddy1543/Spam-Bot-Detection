import os
import sys
import logging
import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from models.gnn_model.graph_dataset import GNNDataModule
from models.gnn_model.evaluate import GNNEvaluator
from models.gnn_model.visualization import GNNVisualizer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class GraphSAGE(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels):
        super(GraphSAGE, self).__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.conv3 = SAGEConv(hidden_channels, out_channels)
        
    def forward(self, x, edge_index):
        # Layer 1
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.3, training=self.training)
        
        # Layer 2 (Node embeddings)
        x = self.conv2(x, edge_index)
        embeddings = F.relu(x)
        x = F.dropout(embeddings, p=0.3, training=self.training)
        
        # Layer 3 (Classification)
        out = self.conv3(x, edge_index)
        return out, embeddings

class GNNTrainer:
    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.output_base = os.path.join(base_dir, 'models', 'gnn_model')
        self.predictions_dir = os.path.join(self.output_base, 'predictions')
        self.embeddings_dir = os.path.join(self.output_base, 'embeddings')
        self.reports_dir = os.path.join(base_dir, 'experiments', 'gnn_reports')
        
    def train(self):
        # 1. Load Data
        data_module = GNNDataModule(self.base_dir)
        data, class_names, user_ids = data_module.get_data()
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {device}")
        
        data = data.to(device)
        
        # 2. Initialize Model
        num_features = data.x.shape[1]
        num_classes = len(class_names)
        
        model = GraphSAGE(num_features, hidden_channels=64, out_channels=num_classes).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
        
        # Add class weights if needed, but we'll stick to standard CrossEntropy for now
        criterion = torch.nn.CrossEntropyLoss()
        
        # 3. Training Loop
        epochs = 200
        best_val_loss = float('inf')
        patience, patience_counter = 20, 0
        
        logger.info("Starting GNN Training...")
        for epoch in range(epochs):
            model.train()
            optimizer.zero_grad()
            
            out, _ = model(data.x, data.edge_index)
            loss = criterion(out[data.train_mask], data.y[data.train_mask])
            loss.backward()
            optimizer.step()
            
            # Validation
            model.eval()
            with torch.no_grad():
                val_out, _ = model(data.x, data.edge_index)
                val_loss = criterion(val_out[data.val_mask], data.y[data.val_mask])
                
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(model.state_dict(), os.path.join(self.output_base, 'best_model.pth'))
            else:
                patience_counter += 1
                
            if patience_counter >= patience:
                logger.info(f"Early stopping triggered at epoch {epoch}")
                break
                
            if epoch % 20 == 0:
                logger.info(f"Epoch {epoch:03d}, Train Loss: {loss:.4f}, Val Loss: {val_loss:.4f}")
                
        # 4. Evaluation & Export
        logger.info("Loading best model for evaluation...")
        model.load_state_dict(torch.load(os.path.join(self.output_base, 'best_model.pth')))
        model.eval()
        
        with torch.no_grad():
            logits, embeddings = model(data.x, data.edge_index)
            probas = F.softmax(logits, dim=1).cpu().numpy()
            
        y_true = data.y.cpu().numpy()
        
        # Evaluate on Test Set
        test_mask = data.test_mask.cpu().numpy()
        GNNEvaluator.evaluate(y_true[test_mask], probas[test_mask], class_names, self.reports_dir)
        
        # Visualize Embeddings (using validation/test nodes)
        eval_mask = data.val_mask | data.test_mask
        GNNVisualizer.visualize_embeddings(
            embeddings[eval_mask], 
            data.y[eval_mask], 
            class_names, 
            self.reports_dir, 
            method='pca'
        )
        
        # Export Probas for Ensemble (Order matters!)
        # The data.x is already in the exact order of master_feature_matrix.parquet
        # We just need to slice the arrays by the original indices to match CatBoost/BERT output format
        # Wait, CatBoost exported train/val/test separately!
        train_mask = data.train_mask.cpu().numpy()
        val_mask = data.val_mask.cpu().numpy()
        
        # The original CatBoost train_probas.npy was just model.predict_proba(X_train)
        # We can extract the exact same subsets because our masks are mapped to CatBoost's train_idx
        # However, to be 100% perfectly aligned, we should just export the FULL probability matrix.
        # And let the ensemble script do the indexing. But to stay consistent with Phase 5/6:
        # We need to extract them based on the masks. But mask boolean arrays lose the original random permutation!
        # Ah! CatBoost used train_test_split which randomized the order. 
        # BERT handled this by using the `get_ordered_user_probas` method!
        
        # Since the ensemble needs the exact same order as CatBoost, let's load CatBoost indices:
        catboost_ckpt = os.path.join(self.base_dir, 'models', 'catboost_model', 'checkpoints')
        train_idx = np.load(os.path.join(catboost_ckpt, 'train_idx.npy'))
        val_idx = np.load(os.path.join(catboost_ckpt, 'val_idx.npy'))
        test_idx = np.load(os.path.join(catboost_ckpt, 'test_idx.npy'))
        
        users_df = pd.read_parquet(os.path.join(self.base_dir, 'datasets', 'features', 'master_feature_matrix.parquet'))
        users_df_filtered = users_df[users_df['account_type'] != 'unknown']
        pos_map = {orig_idx: pos for pos, orig_idx in enumerate(users_df_filtered.index)}
        
        def get_aligned_probas(idx_array):
            pos_array = [pos_map[i] for i in idx_array]
            return probas[pos_array]
            
        train_gnn_probas = get_aligned_probas(train_idx)
        val_gnn_probas = get_aligned_probas(val_idx)
        test_gnn_probas = get_aligned_probas(test_idx)
        
        logger.info("Exporting GNN Probabilities for Ensemble...")
        np.save(os.path.join(self.predictions_dir, "train_gnn_probas.npy"), train_gnn_probas)
        np.save(os.path.join(self.predictions_dir, "val_gnn_probas.npy"), val_gnn_probas)
        np.save(os.path.join(self.predictions_dir, "test_gnn_probas.npy"), test_gnn_probas)
        
        # Export Node Embeddings
        logger.info("Exporting Graph Node Embeddings...")
        torch.save(embeddings.cpu(), os.path.join(self.embeddings_dir, "node_embeddings.pt"))
        
        logger.info("Phase 7 GNN Pipeline Completed Successfully.")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    trainer = GNNTrainer(base_dir)
    trainer.train()
