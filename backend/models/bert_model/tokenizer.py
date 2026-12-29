import logging
from transformers import DistilBertTokenizerFast

logger = logging.getLogger(__name__)

class BERTTokenizer:
    def __init__(self, model_name="distilbert-base-uncased", max_length=128):
        self.model_name = model_name
        self.max_length = max_length
        logger.info(f"Initializing {model_name} tokenizer...")
        self.tokenizer = DistilBertTokenizerFast.from_pretrained(model_name)
        
    def encode(self, texts: list):
        """Tokenizes a list of strings with truncation and padding."""
        return self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors=None # return as lists for Dataset class
        )
