import os
import logging
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)

class GNNVisualizer:
    @staticmethod
    def visualize_embeddings(embeddings, labels, class_names, output_dir, method='pca'):
        logger.info(f"Visualizing GNN embeddings using {method}...")
        os.makedirs(output_dir, exist_ok=True)
        
        if torch.is_tensor(embeddings):
            embeddings = embeddings.cpu().numpy()
        if torch.is_tensor(labels):
            labels = labels.cpu().numpy()
            
        if len(embeddings) > 5000:
            logger.info("Subsampling embeddings for visualization speed...")
            idx = np.random.choice(len(embeddings), 5000, replace=False)
            embeddings = embeddings[idx]
            labels = labels[idx]
            
        if method == 'tsne':
            reducer = TSNE(n_components=2, random_state=42)
        else:
            reducer = PCA(n_components=2, random_state=42)
            
        proj = reducer.fit_transform(embeddings)
        
        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(proj[:, 0], proj[:, 1], c=labels, cmap='viridis', alpha=0.6, s=15)
        
        # Create legend
        handles = []
        for i, name in enumerate(class_names):
            if i in labels:
                color = scatter.cmap(scatter.norm(i))
                patch = plt.Line2D([0], [0], marker='o', color='w', label=name, markerfacecolor=color, markersize=8)
                handles.append(patch)
                
        plt.legend(handles=handles, title="Classes")
        plt.title(f'Node Embeddings Projection ({method.upper()})')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'gnn_embeddings_{method}.png'))
        plt.close()
        
        logger.info(f"Embedding visualization saved to {output_dir}")
