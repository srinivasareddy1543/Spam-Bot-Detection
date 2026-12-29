import os
import logging
import torch
import numpy as np
import matplotlib.pyplot as plt
from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast

logger = logging.getLogger(__name__)

class AttentionAnalyzer:
    def __init__(self, model_path: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading BERT model from {model_path} on {self.device}...")
        
        # Load with output_attentions=True
        self.model = DistilBertForSequenceClassification.from_pretrained(
            model_path, 
            output_attentions=True
        ).to(self.device)
        self.model.eval()
        
        # Always use the base tokenizer corresponding to the model
        self.tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
        
    def analyze_text(self, text: str, output_dir: str, file_prefix: str = "attention"):
        logger.info(f"Analyzing attention for: '{text}'")
        os.makedirs(output_dir, exist_ok=True)
        
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            
        # DistilBERT attentions is a tuple of (layer) where each is (batch, heads, seq_len, seq_len)
        attentions = outputs.attentions
        
        if not attentions:
            logger.warning("No attentions returned by the model.")
            return
            
        # Get last layer attention
        last_layer_attn = attentions[-1][0] # (heads, seq_len, seq_len)
        
        # Average across all heads
        avg_attn = last_layer_attn.mean(dim=0).cpu().numpy() # (seq_len, seq_len)
        
        # We care about how much attention the CLS token (index 0) pays to each token
        cls_attn = avg_attn[0, :]
        
        tokens = self.tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        
        # Plot
        plt.figure(figsize=(10, 6))
        plt.bar(range(len(tokens)), cls_attn)
        plt.xticks(range(len(tokens)), tokens, rotation=90)
        plt.xlabel('Tokens')
        plt.ylabel('Attention Weight (from [CLS])')
        plt.title(f'Token Importance for: {text[:30]}...')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'{file_prefix}_cls_attention.png'))
        plt.close()
        
        logger.info(f"Attention plot saved to {output_dir}")
