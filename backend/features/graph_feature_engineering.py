import pandas as pd
import numpy as np
import networkx as nx
import logging

logger = logging.getLogger(__name__)

class GraphFeatureEngineer:
    """Generates graph intelligence features using NetworkX."""
    
    def __init__(self):
        self.stats = {}
        
    def transform(self, df: pd.DataFrame, users_df: pd.DataFrame) -> pd.DataFrame:
        logger.info("Starting Graph Feature Engineering...")
        
        if df.empty:
            logger.warning("Graph is empty. Returning default zero features.")
            user_features = pd.DataFrame({'user_id': users_df['user_id']})
            for col in ['degree_centrality', 'betweenness_centrality', 'clustering_coefficient', 
                        'pagerank_score', 'community_density', 'reciprocity_score', 'graph_influence_score']:
                user_features[col] = 0.0
            return user_features
            
        # Build directed graph
        G = nx.from_pandas_edgelist(df, 'source_user', 'target_user', create_using=nx.DiGraph())
        
        logger.info(f"Graph built with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
        
        # Calculate features
        logger.info("Calculating degree centrality...")
        in_degree = nx.in_degree_centrality(G)
        out_degree = nx.out_degree_centrality(G)
        
        # Betweenness centrality can be extremely slow. We will approximate if > 10,000 nodes
        k = 100 if G.number_of_nodes() > 10000 else None
        logger.info("Calculating betweenness centrality...")
        betweenness = nx.betweenness_centrality(G, k=k)
        
        logger.info("Calculating clustering coefficient...")
        clustering = nx.clustering(G) # DiGraph clustering is defined
        
        logger.info("Calculating PageRank...")
        try:
            pagerank = nx.pagerank(G, alpha=0.85)
        except:
            pagerank = {n: 0 for n in G.nodes()}
            
        # Map to DataFrame
        all_users = users_df['user_id'].unique()
        features = []
        
        # We need reciprocity at a local node level
        # Approximate by checking mutual edges if small, else proxy with in/out degree ratio
        
        for u in all_users:
            if str(u) in G:
                node = str(u)
            elif u in G:
                node = u
            else:
                features.append({
                    'user_id': u, 'degree_centrality': 0, 'betweenness_centrality': 0,
                    'clustering_coefficient': 0, 'pagerank_score': 0,
                    'community_density': 0, 'reciprocity_score': 0, 'graph_influence_score': 0
                })
                continue
                
            in_d = in_degree.get(node, 0)
            out_d = out_degree.get(node, 0)
            deg_cent = in_d + out_d
            
            # Reciprocity proxy: min(in, out) / max(in, out)
            recip = min(in_d, out_d) / max(max(in_d, out_d), 0.0001)
            
            # Community density proxy: clustering coefficient
            clust = clustering.get(node, 0)
            
            pr = pagerank.get(node, 0)
            bw = betweenness.get(node, 0)
            
            # Influence score = PageRank * OutDegree
            influence = pr * out_d
            
            features.append({
                'user_id': u,
                'degree_centrality': deg_cent,
                'betweenness_centrality': bw,
                'clustering_coefficient': clust,
                'pagerank_score': pr,
                'community_density': clust, # tied to clustering for proxy
                'reciprocity_score': recip,
                'graph_influence_score': influence
            })
            
        user_features = pd.DataFrame(features)
        
        feature_columns = [c for c in user_features.columns if c != 'user_id']
        self.stats['engineered_features_count'] = len(feature_columns)
        self.stats['feature_columns'] = feature_columns
        
        logger.info(f"Graph Feature Engineering Completed. Generated {len(feature_columns)} features.")
        return user_features

    def get_report(self) -> dict:
        return self.stats
