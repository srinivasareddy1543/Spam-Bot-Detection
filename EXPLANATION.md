# SpamBot.ai — Hybrid AI Bot Detection Platform

## Complete Project Explanation

---

# 1. Overview

**SpamBot.ai** is an enterprise-grade cybersecurity platform that detects malicious social media accounts (bots, fake followers, spambots) using a **Hybrid AI architecture** combining three complementary models:

| Model | Role | Weight | What it Analyzes |
|-------|------|--------|-----------------|
| **CatBoost** (Behavioral) | Primary classifier | **70%** | Profile metadata: follower/following ratios, posting frequency, account age, engagement patterns |
| **DistilBERT** (Semantic) | NLP language analysis | **20%** | Tweet text: spam keywords, sentiment, URL/hashtag density, writing style |
| **GraphSAGE** (Structural) | Graph neural network | **10%** | Network topology: follower graph centralities, clustering coefficients, community structure |

The platform supports both **Twitter/X** and **Instagram**, with real-time profile fetching via Apify and TwitterAPI.io providers, and is designed for cybersecurity analysts performing forensic investigations.

---

# 2. Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         SPAMBOT.AI PIPELINE                              │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│  PHASE 1: DATA INGESTION              PHASE 6: BERT NLP MODEL           │
│  ┌─────────────────────────┐          ┌─────────────────────────┐       │
│  │ Cresci-2015             │          │ DistilBERT              │       │
│  │ Cresci-2017             │ ──────►  │ Tweet Classification     │       │
│  │ Twibot-20               │          │ User-Level Aggregation   │       │
│  │ Unified Schema          │          │ Attention Analysis       │       │
│  └──────────┬──────────────┘          └──────────┬──────────────┘       │
│             │                                     │                      │
│             ▼                                     ▼                      │
│  PHASE 2: LOAD + VALIDATE          PHASE 7: GNN GRAPH MODEL             │
│  ┌─────────────────────────┐      ┌─────────────────────────┐            │
│  │ Schema Validation       │      │ GraphSAGE (3-layer)      │            │
│  │ Leakage Detection       │      │ Node Embeddings          │            │
│  │ EDA Reports             │      │ PCA/t-SNE Viz            │            │
│  └──────────┬──────────────┘      └──────────┬──────────────┘            │
│             │                                 │                          │
│             ▼                                 ▼                          │
│  PHASE 3: PREPROCESSING          PHASE 8: ENSEMBLE                      │
│  ┌─────────────────────────┐    ┌─────────────────────────┐              │
│  │ Profile Cleaning        │    │ Weighted Voting          │              │
│  │ Text Cleaning           │    │ Grid Search Optimization │              │
│  │ Normalization           │    │ Ablation Experiments     │              │
│  │ Class Balancing         │    │ (70/20/10 weights)       │              │
│  └──────────┬──────────────┘    └──────────┬──────────────┘              │
│             │                              │                            │
│             ▼                              ▼                            │
│  PHASE 4: FEATURE ENGINEERING  PHASE 9: XAI EXPLAINABILITY              │
│  ┌─────────────────────────┐  ┌─────────────────────────┐               │
│  │ 15 Profile Features     │  │ SHAP Global/Local       │               │
│  │ 8 Text Features         │  │ Ensemble Contributions  │               │
│  │ 5 Temporal Features     │  │ Dashboard JSON Formatter│               │
│  │ 3 Graph Features        │  │ Case Study Generation   │               │
│  │ Feature Selection       │  │                         │               │
│  └──────────┬──────────────┘  └─────────────────────────┘               │
│             │                                                            │
│             ▼                                                            │
│  PHASE 5: CATBOOST MODEL                                                │
│  ┌─────────────────────────────────────────────────────────────────┐     │
│  │ Optuna Hyperparameter Tuning  │  70/15/15 Split                │     │
│  │ Early Stopping                │  SHAP Analysis                 │     │
│  │ Confusion Matrix + ROC        │  Probability Export            │     │
│  └───────────────────────────────┴────────────────────────────────┘     │
│                                                                          │
│  PHASE D: LIVE INFERENCE PIPELINE                                        │
│  ┌─────────────────────────────────────────────────────────────────┐     │
│  │ Input Parse → Provider Chain → Feature Build → Validate         │     │
│  │ → CatBoost Inference → Ensemble → SHAP → Calibration → Report  │     │
│  └─────────────────────────────────────────────────────────────────┘     │
│                                                                          │
│  API LAYER (FastAPI)                                                     │
│  ┌─────────────────────────────────────────────────────────────────┐     │
│  │ /api/predict  /api/xai  /api/analytics  /api/system              │     │
│  │ /api/live/*  /api/history  /api/reports/*                       │     │
│  └─────────────────────────────────────────────────────────────────┘     │
│                                                                          │
│  DATABASE (SQLite + SQLAlchemy)                                          │
│  ┌─────────────────────────────────────────────────────────────────┐     │
│  │ investigations  │  prediction_history  │  exported_reports      │     │
│  └─────────────────────────────────────────────────────────────────┘     │
└─────────────────────────────────────────────────────────────────────────┘
```

---

# 3. Directory Structure

```
SpamBot/
├── README.md                     # Setup & running instructions
├── docker-compose.yml            # Docker Compose (backend + frontend)
│
├── backend/
│   ├── .env                      # API keys (TWITTERAPI_IO_KEY, APIFY_API_TOKEN, etc.)
│   ├── Dockerfile                # Python 3.10-slim Docker build
│   ├── requirements.txt          # Python dependencies
│   │
│   ├── config/
│   │   ├── api_config.yaml       # API host/port/version
│   │   ├── dataset_config.yaml   # Dataset paths & class mappings
│   │   └── trusted_accounts.json # Whitelisted accounts (elonmusk, nasa, etc.)
│   │
│   ├── api/                      # FASTAPI APPLICATION
│   │   ├── main.py               # App setup, CORS, middleware, routers, startup
│   │   ├── schemas/
│   │   │   └── responses.py      # Pydantic models (PredictionResponse, HealthResponse)
│   │   ├── routes/
│   │   │   ├── predict.py        # GET /api/predict/account/{user_id}
│   │   │   ├── xai.py            # GET /api/xai/explain/global
│   │   │   ├── analytics.py      # GET /api/analytics/overview
│   │   │   ├── system.py         # GET /api/system/health
│   │   │   ├── live_input.py     # POST /api/live/{parse,validate,fetch,analyze}
│   │   │   ├── history.py        # GET /api/history/{,stats,id}
│   │   │   └── reports.py        # GET /api/reports/{pdf,csv,view,stats}
│   │   └── services/
│   │       ├── model_loader.py           # Singleton ModelLoader (CatBoost + SHAP + Ensemble)
│   │       └── live_inference_service.py # 8-step live inference orchestrator
│   │
│   ├── database/                 # SQLite + SQLAlchemy
│   │   ├── base.py               # Declarative base
│   │   ├── connection.py         # Engine, WAL mode, session mgmt, schema migrations
│   │   ├── models/
│   │   │   ├── investigation.py           # Full forensic results
│   │   │   ├── prediction_history.py      # Lightweight history
│   │   │   ├── exported_report.py         # Report tracking
│   │   │   └── system_log.py              # System events
│   │   └── repositories/
│   │       └── investigation_repository.py # CRUD + filtering + pagination + stats
│   │
│   ├── models/                   # TRAINED MODELS
│   │   ├── catboost_model/
│   │   │   ├── train.py                   # Trainer: 70/15/15 split, Optuna tuning, training
│   │   │   ├── inference.py               # Inference utilities
│   │   │   ├── evaluate.py                # Confusion matrix, ROC, per-class metrics
│   │   │   ├── save_load.py               # Model serialization
│   │   │   ├── shap_analysis.py           # SHAP global + local explanations
│   │   │   ├── hyperparameter_tuning.py   # Optuna study (30+ trials)
│   │   │   └── checkpoints/              # best_model.cbm, train/val/test indices
│   │   ├── bert_model/
│   │   │   ├── train.py                   # DistilBERT trainer, user-level aggregation
│   │   │   ├── dataset.py                 # TweetDataset, BERTDataModule
│   │   │   ├── tokenizer.py               # BERT tokenizer wrapper
│   │   │   ├── evaluate.py                # Classification report
│   │   │   └── attention_analysis.py      # Attention visualization
│   │   ├── gnn_model/
│   │   │   ├── train.py                   # GraphSAGE (3-layer SAGEConv), early stopping
│   │   │   ├── graph_builder.py           # NetworkX → PyG conversion
│   │   │   ├── graph_dataset.py           # GNNDataModule with train/val/test masks
│   │   │   ├── node_feature_builder.py    # Node feature construction
│   │   │   ├── evaluate.py                # GNN evaluation
│   │   │   └── visualization.py           # PCA/t-SNE embedding visualization
│   │   ├── ensemble_model/
│   │   │   ├── train.py                   # Weight optimization + ablation experiments
│   │   │   ├── data_loader.py             # Load probabilities from all 3 models
│   │   │   ├── evaluate.py                # Ensemble evaluation
│   │   │   └── weighted_voting.py         # Grid search over [0,1] step 0.05
│   │   └── xai/
│   │       ├── shap_explainer.py          # SHAP TreeExplainer for CatBoost
│   │       ├── ensemble_explainer.py      # Ensemble contribution breakdown
│   │       ├── explanation_formatter.py   # Dashboard JSON formatting
│   │       └── run_investigation.py       # Phase 9: case studies + cache export
│   │
│   ├── data_pipeline/
│   │   ├── run_pipeline.py                # Phase 2: Load → Validate → EDA → Parquet
│   │   ├── run_preprocessing.py           # Phase 3: Clean → Normalize → Balance
│   │   ├── loaders/
│   │   │   ├── base_loader.py             # Abstract base loader
│   │   │   ├── cresci_2015_loader.py      # TFP/INT/TWT/E13/FSF files
│   │   │   ├── cresci_2017_loader.py      # genuine/traditional/social/fake_followers
│   │   │   ├── twibot20_loader.py         # JSON format
│   │   │   └── unified_loader.py          # Unified schema merging
│   │   ├── preprocessors/
│   │   │   ├── profile_preprocessor.py    # Missing value handling, outlier capping
│   │   │   ├── text_preprocessor.py       # Text cleaning pipeline
│   │   │   ├── graph_preprocessor.py      # Graph edge cleaning
│   │   │   ├── normalization.py           # MinMax scaling
│   │   │   └── balancing.py               # Class distribution analysis
│   │   ├── validators/
│   │   │   └── schema_validator.py        # Schema + label validation
│   │   └── leakage_checks/
│   │       └── leakage_detector.py        # Cross-dataset duplicate detection
│   │
│   ├── features/
│   │   ├── run_feature_engineering.py     # Phase 4 orchestrator
│   │   ├── profile_feature_engineering.py # 15+ behavioral/ratio features
│   │   ├── text_feature_engineering.py    # 10+ NLP/linguistic features
│   │   ├── temporal_feature_engineering.py # 5 temporal features
│   │   ├── graph_feature_engineering.py   # 7 graph features (NetworkX)
│   │   └── feature_selector.py            # Correlation filtering, RF/MI ranking
│   │
│   ├── live_pipeline/
│   │   ├── providers/
│   │   │   ├── __init__.py                # fetch_live_profile() + engagement metrics
│   │   │   ├── registry.py                # ProviderRegistry with fallback chains
│   │   │   ├── base_provider.py           # Abstract provider interface
│   │   │   ├── instagram_provider.py      # Apify Instagram Profile Scraper (400 lines)
│   │   │   ├── apify_twitter_provider.py  # Apify Twitter Scraper
│   │   │   ├── twitterapi_provider.py     # TwitterAPI.io (retry, rate-limit, health)
│   │   │   ├── demo_provider.py           # Simulated fallback data
│   │   │   ├── cache_provider.py          # In-memory cache pass-through
│   │   │   └── scraper_provider.py        # Web scraping fallback
│   │   ├── parsers/
│   │   │   ├── __init__.py                # Master parse_social_input() routing
│   │   │   ├── generic_parser.py          # Base URL/handle detection
│   │   │   ├── twitter_parser.py          # Twitter/X URL validation (max 15 chars)
│   │   │   └── instagram_parser.py        # Instagram URL validation
│   │   ├── feature_engineering/
│   │   │   ├── live_feature_builder.py    # Master builder (28 features, schema-aligned)
│   │   │   ├── behavioral_features.py     # 16 behavioral features
│   │   │   ├── text_features.py           # 8 text features
│   │   │   ├── temporal_features.py       # 5 temporal features
│   │   │   └── graph_features.py          # 3 graph heuristic proxies
│   │   ├── cache/
│   │   │   └── live_cache.py              # TTL memory cache (3600s default)
│   │   └── validators/
│   │       └── feature_consistency_validator.py  # Schema validation + auto-fix
│   │
│   └── services/
│       ├── report_service.py              # Report orchestration + SHAP chart generation
│       ├── csv_generator.py               # Flat CSV export (14 fields)
│       ├── pdf_generator.py               # ReportLab PDF (professional forensic report)
│       └── calibration_service.py         # Calibration rules (trusted, org, verified)
│
└── frontend/
    ├── package.json               # React 19, Vite 8, Recharts, Framer Motion, Zustand
    ├── vite.config.js             # Vite + React plugin
    ├── tailwind.config.js         # Tailwind CSS v4
    └── postcss.config.js          # PostCSS config
```

---

# 4. Data Pipeline (Phases 1-4)

## Datasets Used

| Dataset | Accounts | Classes | Source |
|---------|----------|---------|--------|
| **Cresci-2015** | ~5,200 | genuine_user, traditional_spambot, fake_follower | TFP/INT/TWT/E13/FSF CSV files |
| **Cresci-2017** | ~21,000 | genuine, traditional_spambot, social_spambot, fake_follower | 8 CSV files |
| **Twibot-20** | ~229,000 | human, bot | JSON format |

## Phase 2: Data Loading (`data_pipeline/run_pipeline.py`)

1. **UnifiedLoader** loads all three datasets via Cresci2015Loader, Cresci2017Loader, Twibot20Loader
2. **LeakageDetector** removes cross-dataset duplicates
3. **DatasetValidator** checks schema compliance and label validity
4. **EDA generation**: class distribution bar chart, dataset statistics report
5. **Export**: master_users.parquet, master_tweets.parquet, master_graph.parquet

## Phase 3: Preprocessing (`data_pipeline/run_preprocessing.py`)

1. **ProfilePreprocessor**: handles missing values, caps outliers at 99th percentile
2. **Normalizer**: applies MinMax scaling to numeric columns (followers_count, friends_count, etc.)
3. **BalancingAnalyzer**: analyzes class distribution and generates balance report
4. **TextPreprocessor**: tweet text cleaning pipeline
5. **GraphPreprocessor**: removes self-loops, deduplicates edges
6. **Export**: clean_users.parquet, clean_tweets.parquet, clean_graph.parquet

## Phase 4: Feature Engineering (`features/run_feature_engineering.py`)

4 modules produce feature matrices that are merged into a master_feature_matrix.parquet:

### Profile Features (16 features)
- `follower_following_ratio` — followers / max(following, 1)
- `engagement_ratio` — (likes + retweets) / (posts × max(followers, 1))
- `account_age_days` — days since account creation
- `tweets_per_day` — statuses / account_age
- `favorites_per_day` — favorites / account_age
- `social_reputation_score` — followers / (followers + following + 1)
- `posting_consistency_score` — min(tweets_per_day / 10.0, 1.0)
- `posting_activity_score` — min(tweets_per_day / 5.0, 1.0)
- `suspicious_follow_ratio` — 1 if following > 500 AND ratio < 0.1
- `extreme_activity_flag` — 1 if tweets_per_day > 50
- `low_engagement_flag` — 1 if followers > 100 AND engagement_ratio < 0.001
- `username_numeric_ratio` — digit count / username length
- `profile_entropy_score` — Shannon entropy of bio text
- `bio_length`, `verified_flag`, `business_flag`

### Text Features (8 features)
- `avg_tweet_length` — mean character length
- `uppercase_ratio` — uppercase letters / total letters
- `punctuation_density` — punctuation count / length
- `spam_keyword_score` — keyword matches / 5.0 (capped at 1.0)
- `emoji_density` — emoji count / word count
- `url_density` — URL count / word count
- `hashtag_density` — hashtag count / word count
- `mention_density` — @mention count / word count

Spam keywords detected: follow back, free, click link, earn money, crypto, bitcoin, giveaway, win, prize, dm me, check bio, make money, get rich, forex, NFT, investment, limited time, buy now, subscribe, promotion, discount, sale, followers, gain followers, get followers

### Temporal Features (5 features)
- `posting_interval_mean` — mean hours between posts
- `posting_interval_std` — std dev of intervals
- `nighttime_activity_ratio` — posts between 10PM-6AM / total
- `burst_posting_score` — intervals < 10 minutes / total intervals
- `activity_regularization_score` — 1 / (1 + CV) where CV = std/mean

### Graph Features (3 features)
- `degree_centrality` — (followers + following) / 100000 (capped at 1.0)
- `betweenness_centrality` — (avg_retweets × statuses) / followers × 0.01 (capped at 1.0)
- `clustering_coefficient` — (avg_likes + avg_retweets) / (followers × 0.1) (capped at 1.0)

### Feature Selection
- NaN/Inf detection with median filling
- Constant column removal
- High-correlation removal (>0.98 threshold)
- Random Forest + Mutual Information ranking

---

# 5. Model Training Pipeline (Phases 5-9)

## Phase 5: CatBoost — Behavioral Model (`models/catboost_model/`)

**Architecture**: Gradient-boosted decision trees optimized for categorical features

**Training Process**:
1. **70/15/15 stratified split** preserving class distribution
2. **Optuna hyperparameter tuning** (10+ trials): iterations, learning_rate, depth, l2_leaf_reg, border_count
3. Final model trained with early stopping (30 rounds)
4. Class index mapping: 0=genuine_user, 1=fake_follower, 2=social_spambot, 3=traditional_spambot

**Outputs**:
- `checkpoints/best_model.cbm` — trained CatBoost model
- `checkpoints/{train,val,test}_idx.npy` — split indices for ensemble alignment
- `predictions/{train,val,test}_probas.npy` — probability arrays
- SHAP global + local analysis
- Confusion matrix, ROC curves, per-class metrics

## Phase 6: BERT — Semantic Model (`models/bert_model/`)

**Architecture**: DistilBERT (distilbert-base-uncased) for sequence classification

**Training Process**:
1. BERTDataModule loads tweets and samples max_tweets_per_user
2. Tokenization via DistilBERT tokenizer
3. TrainingArguments: 2 epochs, batch_size=32, fp16 if GPU available
4. Tweet-level predictions aggregated to user-level via mean
5. User-level probabilities aligned to CatBoost's split indices

**Outputs**:
- `checkpoints/best_model/` — saved HuggingFace model
- `predictions/{train,val,test}_bert_probas.npy` — user-level probabilities
- Attention analysis on sample spam/genuine texts

## Phase 7: GNN — Structural Model (`models/gnn_model/`)

**Architecture**: 3-layer GraphSAGE with skip connections and dropout

```
Input → SAGEConv(64) → ReLU → Dropout(0.3)
     → SAGEConv(64) → ReLU → Dropout(0.3)
     → SAGEConv(num_classes) → Softmax
```

**Training Process**:
1. GNNDataModule builds PyG Data object from graph + features
2. Adam optimizer (lr=0.01, weight_decay=5e-4)
3. 200 epochs max, early stopping (patience=20)
4. Node embeddings extracted for PCA/t-SNE visualization

**Outputs**:
- `best_model.pth` — trained GraphSAGE weights
- `predictions/{train,val,test}_gnn_probas.npy` — aligned with CatBoost split
- `embeddings/node_embeddings.pt` — 64-dim node embeddings
- PCA visualization

## Phase 8: Ensemble — Weighted Voting (`models/ensemble_model/`)

**Approach**: Soft voting with grid-search optimized weights

**Weight Optimization**:
- Grid search over [0, 1] in steps of 0.05
- Maximizes Macro F1 on validation set
- **Default weights: CatBoost=0.70, BERT=0.20, GNN=0.10**

**Ablation Experiments**:
| Ablation | Models | Purpose |
|----------|--------|---------|
| A | CatBoost only | Baseline behavioral |
| B | CatBoost + BERT | Behavioral + semantic |
| C | CatBoost + GNN | Behavioral + structural |
| D | Full Ensemble | All three combined |

## Phase 9: XAI — Explainability (`models/xai/`)

1. **SHAPExplainer**: generates global feature importance via CatBoost native SHAP values, and local explanations per user (top 5 SHAP factors)
2. **EnsembleExplainer**: breaks down prediction into behavioral/semantic/structural contributions
3. **ExplanationFormatter**: translates technical features into human-readable behavioral summaries
4. **run_investigation.py**: generates case studies for each class, exports `explanation_cache.json` for the dashboard API

---

# 6. Live Inference Pipeline (Phase D)

## Step-by-Step Flow (`api/services/live_inference_service.py`)

### Step 1: Parse Input
The `parse_social_input()` function handles:
- Twitter/X URLs → `@username`
- Instagram URLs → `@username`
- Raw handles → Twitter by default
- Validates format (Twitter: max 15 chars, alphanumeric + underscore)

### Step 2: Fetch Profile (Provider Chain)
The `ProviderRegistry` implements a fallback chain:

**Twitter Chain**: ApifyTwitterProvider → TwitterAPI.io → CacheProvider → DemoProvider

**Instagram Chain** (strict mode): InstagramProvider (Apify) → CacheProvider
- Instagram NEVER falls back to DemoProvider (hard stop if Apify fails)
- This ensures only real Instagram data is used

Each provider normalizes profile fields to a standardized schema:
- `followers_count`, `following_count`, `statuses_count`, `verified`
- `bio`, `account_created_at`, `profile_image`
- `recent_posts`: list of post dicts with text, timestamps, likes, retweets, replies

### Step 3: Build Feature Vector
`build_live_feature_vector()` assembles 28 features across 4 modules:

| Module | Features | Source |
|--------|----------|--------|
| Behavioral | 16 features | Profile metadata + post engagement |
| Temporal | 5 features | Post timestamps |
| Text | 8 features | Post text content |
| Graph | 3 features | Followers/following heuristics |

Features are validated against `feature_schema.json` which defines the exact 28-feature training schema. Missing features get median fallback. Log1p transformation is applied to skewed features (ratios, age, intervals).

### Step 4: Validate Consistency
`validate_feature_vector()` checks:
1. Column count matches training schema (28)
2. No missing or extra columns
3. Correct column ordering
4. No NaN or Inf values
5. Dtype compatibility
Auto-fixes any issues with median values from training distribution.

### Step 5: CatBoost Inference
The pre-loaded CatBoost model (`best_model.cbm`) runs inference:
- Input: 28 features in exact training order
- Output: 4-class probability distribution
- Prediction: argmax of probabilities
- Confidence: probability of predicted class

### Step 6: Ensemble Modifiers
Lightweight ensemble contribution estimation:
- **BERT proxy**: spam_keyword_score drives semantic contribution
- **GNN proxy**: clustering_coefficient drives structural contribution
- **Final confidence**: 0.70 × CatBoost + 0.20 × BERT + 0.10 × GNN
- Platform-specific confidence penalties:
  - Non-Apify Twitter sources: -10%
  - Zero posts used: -20%
  - Non-Apify Instagram sources: -10%

### Step 7: SHAP Local Explanation
CatBoost native ShapValues provide per-feature contributions for the predicted class. Top 5 contributing features are extracted with their direction and magnitude. If SHAP fails, feature deviation from training medians is used as fallback.

### Step 8: Calibration + Risk + Response
`calibrate_prediction()` applies business rules:

| Rule | Condition | Effect |
|------|-----------|--------|
| Rule 1 | Confidence < 60% | Display "LOW CONFIDENCE / NEEDS REVIEW" |
| Rule 2 | Verified + confidence < 65% | "Needs Analyst Review" |
| Rule 3 | Followers > 100K + engagement > 0.005 + bot | Confidence × 0.70 |
| Rule 4 | Organization/government/verified + bot | Confidence × 0.75 |
| Rule 5 | Whitelisted username | Force "Genuine (Whitelisted)" |

**Trusted accounts** (from `trusted_accounts.json`): elonmusk, openai, nasa, github, whitehouse, google, microsoft, cdcgov, isro, cristiano, mrbeast, humansofny

**Class → Risk mapping**:
| Prediction | Default Risk |
|------------|--------------|
| genuine_user | Low Risk — Genuine Account |
| fake_follower | High Risk — Fake Follower Detected |
| social_spambot | Critical Bot Activity — Social Spambot |
| traditional_spambot | Critical Bot Activity — Traditional Spambot |

### Response Assembly
The final response includes:
- Prediction, display label, confidence, risk level
- Model contributions (behavioral/semantic/structural %)
- SHAP top factors (feature + contribution)
- Semantic signals (spam_language, url_density, hashtag_flooding, aggressive_caps)
- Graph signals (isolated_node, no_organic_cluster)
- Behavioral narrative (human-readable forensic summary)
- Warnings (demo data, unavailable sources)
- Live data verification (follower count, source, real vs demo)
- Feature validation report
- Debug info (provider, latency, feature vector)

---

# 7. Live Providers Detail

## Instagram Provider (`live_pipeline/providers/instagram_provider.py`)

- Uses **Apify Instagram Profile Scraper** actor
- Two execution paths: apify-client SDK v3, or raw HTTP fallback
- Deep debug instrumentation (Phase D.7.5) logs: field mapping, required field verification, raw response export
- Field mapping: `followersCount` → `followers_count`, `followsCount` → `following_count`, `biography` → `bio`, etc.
- Extracts posts from `latestPosts` nested structure
- Normalizes like count (`likesCount`), comment count (`commentsCount`), video views

## Twitter Providers

### ApifyTwitterProvider
- Uses Apify Twitter Scraper actor
- Fetches profile + timeline data

### TwitterAPI.io Provider (`live_pipeline/providers/twitterapi_provider.py`)
- Rate-limited: minimum 5-second interval between requests
- Retry logic: 3 retries with exponential backoff (5s → 10s → 20s)
- Handles 429 (rate limit), 500/502/503/504 (server errors)
- Reads API key from `.env` file
- Endpoints: `/twitter/user/info`, `/twitter/user/last_tweets`
- Health check: `/oapi/my/info` with credit balance

## Cache Provider (`live_pipeline/cache/live_cache.py`)
- In-memory TTL cache (default 3600 seconds / 1 hour)
- Key format: `{platform}_{username}`
- Used between provider chain steps

---

# 8. REST API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Root — API status |
| GET | `/docs` | Swagger UI documentation |
| GET | `/api/predict/account/{user_id}` | Get prediction for cached user |
| GET | `/api/xai/explain/global` | Global feature importance |
| GET | `/api/analytics/overview` | Dashboard stats (total analyzed, bots detected) |
| GET | `/api/system/health` | Health check (version, GPU, models loaded) |
| POST | `/api/live/parse` | Parse social media URL/handle |
| POST | `/api/live/validate` | Validate input format (no exception) |
| POST | `/api/live/fetch` | Fetch profile from provider chain |
| POST | `/api/live/analyze` | Full live inference pipeline |
| GET | `/api/history/` | Paginated investigation history |
| GET | `/api/history/stats` | Aggregate statistics |
| GET | `/api/history/{id}` | Single investigation detail |
| GET | `/api/reports/view/{id}` | Report JSON preview |
| GET | `/api/reports/pdf/{id}` | Download forensic PDF |
| GET | `/api/reports/csv/{id}` | Download forensic CSV |
| GET | `/api/reports/stats` | Report generation stats |

---

# 9. Database Schema

## `investigations` table
| Column | Type | Description |
|--------|------|-------------|
| id | UUID (PK) | Unique investigation ID |
| username | VARCHAR(100) | Account username |
| platform | VARCHAR(30) | twitter / instagram |
| prediction | VARCHAR(50) | Raw model prediction |
| confidence | FLOAT | Confidence score (0-1) |
| risk_level | VARCHAR(100) | Computed risk level |
| raw_prediction | VARCHAR(50) | Before calibration |
| raw_confidence | FLOAT | Before calibration |
| calibrated_display_label | VARCHAR(100) | After calibration |
| display_confidence | FLOAT | After calibration |
| review_required | INTEGER | 0/1 boolean flag |
| model_contributions | JSON | Ensemble breakdown |
| top_factors | JSON | SHAP top 5 features |
| semantic_signals | JSON | Text-based detections |
| graph_signals | JSON | Graph-based detections |
| behavioral_summary | TEXT | Human-readable narrative |
| ensemble_narrative | TEXT | Model contribution summary |
| followers_count | INTEGER | Snapshot at analysis time |
| following_count | INTEGER | Snapshot at analysis time |
| statuses_count | INTEGER | Snapshot at analysis time |
| bio_snippet | VARCHAR(300) | Bio snapshot |
| provider_source | VARCHAR(50) | Which provider served data |
| latency_ms | FLOAT | Inference latency |
| created_at | DATETIME | Auto-timestamp |

## `prediction_history` table
Lightweight history with investigation_id, username, platform, prediction, confidence, risk_level, provider_source

## `exported_reports` table
Tracks generated reports with investigation_id, username, format (pdf/csv), file_path, created_at

## `system_logs` table
Event log with level, event type, message, username, timestamp

---

# 10. PDF Forensic Report

The PDF report generator (`services/pdf_generator.py`) produces professional A4 documents with:

1. **Cover Header**: Dark navy banner with SpamBot.ai branding
2. **Executive Summary**: Account info, prediction, confidence, risk level, recommendation
3. **Profile Information**: Platform, username, followers, following, posts, verification, bio, data sources
4. **Detection Result**: Prediction category, display label, ensemble confidence, risk level, review status, live data verification
5. **Model Contributions Table**: Behavioral (CatBoost) %, Semantic (BERT) %, Structural (GNN) % with role descriptions
6. **SHAP Feature Impact Chart**: Matplotlib-generated horizontal bar chart (red for bot-pushing, green for genuine-pushing)
7. **SHAP Factor Table**: Feature name, contribution value, impact direction
8. **Behavioral Summary**: Forensic narrative
9. **Live Data Verification**: Fetched counts, scraper source, live vs demo status
10. **Warnings**: Any inference caveats
11. **Footer**: Generated timestamp, case ID on every page

---

# 11. Calibration Service

Located at `services/calibration_service.py`, applies post-inference business rules:

**Trusted accounts whitelist** is loaded from `config/trusted_accounts.json`
**Calibration threshold** loaded from `experiments/real_world_validation/best_threshold.json` (default: 0.60)

**Calibration logic flow**:
1. Extract username, verified status, followers, engagement ratio
2. Detect org/gov accounts via category keywords and username patterns
3. Apply confidence dampening (Rule 3/4) for high-follower orgs and verified accounts
4. Check against calibration threshold for "Needs Review" status
5. Whitelisted accounts get forced "Genuine (Whitelisted)" label
6. Compute final risk level string

---

# 12. Icons/Symbols Legend

| Symbol | Meaning |
|--------|---------|
| ✓ | Data source verified / live |
| ✗ | Data source failed / unavailable |
| ⚠️ | Warning — demo/fallback data or partial data |

---

# 13. Risk Levels

| Risk Level | Criteria |
|------------|----------|
| Low Risk — Genuine Account | predicted genuine_user |
| Low-Confidence Detection | confidence < 60% |
| Medium Risk — [type] | confidence 60-80% + spambot/fake_follower |
| High Risk — Fake Follower Detected | predicted fake_follower ≥ 80% |
| Critical Bot Activity — [type] | predicted spambot ≥ 80% |
| Needs Analyst Review | verified + confidence < 65%, or flagged by rules |

---

# 14. Key Design Decisions

1. **CatBoost as primary (70%)**: Most reliable for structured profile metadata; gradient boosting handles mixed data types natively; fast inference (~5ms)

2. **DistilBERT for semantics (20%)**: Lighter than BERT-base while maintaining 97% performance; tweet-level predictions aggregated to user-level via mean pooling

3. **GraphSAGE for structure (10%)**: Inductive node embedding enables generalization to unseen nodes; 3-layer architecture captures 2-hop neighborhood information

4. **Instagram strict mode (Phase D.7.4)**: No demo fallback for Instagram — only real Apify data accepted; hard error with 503 status if provider unavailable

5. **Provider fallback chain**: Graceful degradation — primary → secondary → cache → demo (Twitter only); each step logs failures for debugging

6. **Feature consistency validation**: Every live inference vector is checked against the 28-feature training schema before CatBoost runs, preventing silent degradation

7. **SQLite with WAL mode**: Optimized for read-heavy forensic workloads; auto-migration for schema evolution

8. **Calibration overrides raw model**: Business rules (trusted accounts, org detection, confidence dampening) applied as post-processing without retraining
