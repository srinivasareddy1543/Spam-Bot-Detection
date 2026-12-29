import os
import sys
import logging
import numpy as np
import pandas as pd
import torch
from transformers import (DistilBertForSequenceClassification, Trainer, 
                          TrainingArguments, DataCollatorWithPadding)
from scipy.special import softmax

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from models.bert_model.dataset import BERTDataModule, TweetDataset
from models.bert_model.tokenizer import BERTTokenizer
from models.bert_model.evaluate import BERTEvaluator

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class BERTTrainer:
    def __init__(self, base_dir: str):
        self.base_dir = base_dir
        self.output_base = os.path.join(base_dir, 'models', 'bert_model')
        self.checkpoints_dir = os.path.join(self.output_base, 'checkpoints')
        self.predictions_dir = os.path.join(self.output_base, 'predictions')
        self.embeddings_dir = os.path.join(self.output_base, 'embeddings')
        self.reports_dir = os.path.join(base_dir, 'experiments', 'bert_reports')
        
        for d in [self.checkpoints_dir, self.predictions_dir, self.embeddings_dir, self.reports_dir]:
            os.makedirs(d, exist_ok=True)
            
    def aggregate_user_probabilities(self, df, probas, embeddings=None):
        """Aggregates tweet-level predictions to user-level using mean."""
        logger.info("Aggregating NLP predictions to user level...")
        
        # Add probabilities to df
        for i in range(probas.shape[1]):
            df[f'prob_{i}'] = probas[:, i]
            
        prob_cols = [f'prob_{i}' for i in range(probas.shape[1])]
        
        if embeddings is not None:
            # We would aggregate embeddings similarly
            pass
            
        user_agg = df.groupby('user_id')[prob_cols].mean().reset_index()
        
        # We need to make sure the order matches the CatBoost indices!
        # Because the ensemble assumes row i is the same user across all arrays.
        return user_agg
        
    def get_ordered_user_probas(self, user_agg, split_name):
        catboost_ckpt = os.path.join(self.base_dir, 'models', 'catboost_model', 'checkpoints')
        idx = np.load(os.path.join(catboost_ckpt, f'{split_name}_idx.npy'))
        
        users_df = pd.read_parquet(os.path.join(self.base_dir, 'datasets', 'features', 'master_feature_matrix.parquet'))
        target_users = users_df.loc[idx, 'user_id'].values
        
        # Map user_id to probabilities
        prob_cols = [c for c in user_agg.columns if c.startswith('prob_')]
        user_prob_dict = user_agg.set_index('user_id')[prob_cols].to_dict('index')
        
        # Handle cases where a user might have had 0 tweets in the dataset
        # We fill with uniform probability if missing
        num_classes = len(prob_cols)
        uniform_prob = [1.0 / num_classes] * num_classes
        
        ordered_probas = []
        for uid in target_users:
            if uid in user_prob_dict:
                ordered_probas.append([user_prob_dict[uid][c] for c in prob_cols])
            else:
                ordered_probas.append(uniform_prob)
                
        return np.array(ordered_probas)

    def run(self, max_tweets_per_user=10):
        # 1. Load Data
        data_module = BERTDataModule(self.base_dir)
        train_df, val_df, test_df, class_names = data_module.load_and_sample(max_tweets_per_user)
        num_classes = len(class_names)
        
        # 2. Tokenize
        tokenizer_wrapper = BERTTokenizer()
        tokenizer = tokenizer_wrapper.tokenizer
        
        logger.info("Tokenizing datasets...")
        train_encodings = tokenizer_wrapper.encode(train_df['text'].fillna("").tolist())
        val_encodings = tokenizer_wrapper.encode(val_df['text'].fillna("").tolist())
        test_encodings = tokenizer_wrapper.encode(test_df['text'].fillna("").tolist())
        
        train_dataset = TweetDataset(train_encodings, train_df['target'].tolist(), train_df['text'].tolist(), train_df['user_id'].tolist())
        val_dataset = TweetDataset(val_encodings, val_df['target'].tolist(), val_df['text'].tolist(), val_df['user_id'].tolist())
        test_dataset = TweetDataset(test_encodings, test_df['target'].tolist(), test_df['text'].tolist(), test_df['user_id'].tolist())
        
        # 3. Model
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {device}")
        
        model = DistilBertForSequenceClassification.from_pretrained(
            "distilbert-base-uncased", 
            num_labels=num_classes
        )
        model.to(device)
        
        # 4. Training Arguments
        # Shorter epochs for speed
        training_args = TrainingArguments(
            output_dir=self.checkpoints_dir,
            num_train_epochs=2,
            per_device_train_batch_size=32,
            per_device_eval_batch_size=64,
            warmup_ratio=0.1,
            weight_decay=0.01,
            logging_dir=os.path.join(self.reports_dir, 'logs'),
            logging_steps=50,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            fp16=torch.cuda.is_available()
        )
        
        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
        
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            processing_class=tokenizer,
            data_collator=data_collator,
        )
        
        # 5. Train
        logger.info("Starting BERT Training...")
        trainer.train()
        
        # 6. Predict on all splits
        logger.info("Generating predictions on all splits...")
        
        train_preds = trainer.predict(train_dataset)
        val_preds = trainer.predict(val_dataset)
        test_preds = trainer.predict(test_dataset)
        
        train_probas = softmax(train_preds.predictions, axis=1)
        val_probas = softmax(val_preds.predictions, axis=1)
        test_probas = softmax(test_preds.predictions, axis=1)
        
        # Evaluate on test set (Tweet Level)
        BERTEvaluator.evaluate(test_preds.label_ids, test_probas, class_names, self.reports_dir)
        
        # 7. Aggregate to User Level and Align
        train_user_agg = self.aggregate_user_probabilities(train_df, train_probas)
        val_user_agg = self.aggregate_user_probabilities(val_df, val_probas)
        test_user_agg = self.aggregate_user_probabilities(test_df, test_probas)
        
        train_aligned = self.get_ordered_user_probas(train_user_agg, "train")
        val_aligned = self.get_ordered_user_probas(val_user_agg, "val")
        test_aligned = self.get_ordered_user_probas(test_user_agg, "test")
        
        # 8. Export Probas for Ensemble
        logger.info("Exporting User-Level Probabilities for Ensemble...")
        np.save(os.path.join(self.predictions_dir, "train_bert_probas.npy"), train_aligned)
        np.save(os.path.join(self.predictions_dir, "val_bert_probas.npy"), val_aligned)
        np.save(os.path.join(self.predictions_dir, "test_bert_probas.npy"), test_aligned)
        
        # Save model
        trainer.save_model(os.path.join(self.checkpoints_dir, "best_model"))
        
        # 9. Attention Analysis
        try:
            from models.bert_model.attention_analysis import AttentionAnalyzer
            analyzer = AttentionAnalyzer(os.path.join(self.checkpoints_dir, "best_model"))
            sample_spam = "Get 500 free followers now! Click the link below to subscribe and earn crypto money!"
            sample_gen = "Had a great time at the park today with my dog. The weather was perfect."
            analyzer.analyze_text(sample_spam, self.reports_dir, "spam_example")
            analyzer.analyze_text(sample_gen, self.reports_dir, "genuine_example")
        except Exception as e:
            logger.error(f"Failed to run attention analysis: {e}")
            
        logger.info("Phase 6 NLP Pipeline Completed Successfully.")

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    trainer = BERTTrainer(base_dir)
    # Capping at 1 tweet per user to ensure quick iteration on CPU as requested
    trainer.run(max_tweets_per_user=1)
