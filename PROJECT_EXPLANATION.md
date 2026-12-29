# SpamBot.ai — Complete Project Documentation

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [High Level System Architecture](#2-high-level-system-architecture)
3. [Complete Folder Structure Explanation](#3-complete-folder-structure-explanation)
4. [Backend Folder Deep Dive](#4-backend-folder-deep-dive)
5. [Live Data Collection Layer](#5-live-data-collection-layer)
6. [Feature Engineering Layer](#6-feature-engineering-layer)
7. [Machine Learning Layer (CatBoost)](#7-machine-learning-layer-catboost)
8. [DistilBERT Semantic Intelligence Layer](#8-distilbert-semantic-intelligence-layer)
9. [GraphSAGE Structural Intelligence Layer](#9-graphsage-structural-intelligence-layer)
10. [Ensemble Layer](#10-ensemble-layer)
11. [Calibration Layer](#11-calibration-layer)
12. [Explainable AI Layer](#12-explainable-ai-layer)
13. [Investigation Workflow](#13-investigation-workflow)
14. [Database Layer](#14-database-layer)
15. [Report Generation Layer](#15-report-generation-layer)
16. [Frontend Architecture](#16-frontend-architecture)
17. [API Endpoints](#17-api-endpoints)
18. [Experiments Folder](#18-experiments-folder)
19. [Model Training Workflow](#19-model-training-workflow)
20. [Deployment Architecture](#20-deployment-architecture)
21. [Performance Metrics](#21-performance-metrics)
22. [Real World Example](#22-real-world-example)
23. [Research Contributions](#23-research-contributions)
24. [Viva Questions and Answers](#24-viva-questions-and-answers)
25. [Complete Project Summary](#25-complete-project-summary)

---

## 1. Project Overview

### What SpamBot.ai Is

SpamBot.ai is an enterprise-grade hybrid AI cybersecurity platform purpose-built for detecting malicious and inauthentic accounts on social media networks. Rather than relying on a single detection technique, SpamBot.ai combines three fundamentally different artificial intelligence paradigms — gradient-boosted decision trees for behavioral analysis, transformer-based language models for semantic understanding, and graph neural networks for structural/network analysis — into a unified ensemble that produces highly accurate, explainable forensic reports.

The platform is built as a full-stack web application: a Python/FastAPI backend handles all machine learning inference, data collection, feature engineering, and report generation, while a React/TypeScript frontend provides an interactive dashboard for cybersecurity analysts.

### What Problem It Solves

Social media platforms face an epidemic of inauthentic accounts. Bots spread misinformation, fake followers inflate social capital, social spambots manipulate discourse, and traditional spambots distribute malware and phishing links. Individual platforms attempt to detect these accounts, but their methods are opaque, inconsistently applied, and often ineffective against sophisticated adversaries.

SpamBot.ai solves this by providing a third-party, transparent, forensically rigorous analysis tool. Anyone can input a social media handle and receive a detailed, explainable determination of whether that account is automated or authentic. The system is designed for:

- **Cybersecurity researchers** studying bot networks
- **Social media managers** vetting influencer accounts
- **Journalists** investigating coordinated inauthentic behavior
- **Platform integrity teams** augmenting internal detection
- **Academic researchers** studying social bot detection

### Why Social Bot Detection Is Important

Social bots pose a multifaceted threat:

- **Misinformation amplification**: Bots amplify false narratives, creating artificial consensus
- **Financial fraud**: Fake followers defraud brands paying for influencer marketing
- **Political manipulation**: Bot armies sway public opinion during elections
- **Reputation damage**: Bot-driven harassment campaigns target individuals
- **Platform degradation**: Spam degrades user experience and trust

Traditional detection methods (simple rule-based heuristics, single-model ML) fail against increasingly sophisticated bots that mimic human behavior. SpamBot.ai's multi-modal approach catches bots that evade any single detection method.

### Target Users

- **Security Operations Center (SOC) analysts** investigating suspicious accounts
- **Threat intelligence researchers** mapping bot networks
- **Brand protection teams** identifying inauthentic engagement
- **Academic researchers** studying online manipulation
- **Platform integrity teams** augmenting internal detection
- **General public** seeking transparency about account authenticity

### Supported Platforms

**Twitter/X**: Full support via the Apify Twitter Scraper actor and TwitterAPI.io API. Profile metadata (followers, following, post count, verification status, bio) and up to 10 recent tweets are collected for analysis.

**Instagram**: Full support via the Apify Instagram Profile Scraper actor. Profile metadata (followers, following, post count, verification status, bio, business status) and recent posts with engagement metrics are collected.

### End-to-End Workflow

```
User Input (handle/URL)
  → Input Parsing & Validation
    → Provider Selection (Twitter/Instagram)
      → Live Data Scraping (Apify / API)
        → Feature Engineering (28 features)
          → Feature Validation & Alignment
            → CatBoost Behavioral Inference
              → Ensemble Soft Voting
                → Calibration Layer
                  → SHAP Explainability
                    → Database Persistence
                      → Dashboard Rendering
                        → PDF/CSV Report Generation
```

---

## 2. High Level System Architecture

The system implements a multi-stage pipeline where each stage transforms data and passes it to the next.

### Complete Pipeline Diagram

```
┌─────────────┐    ┌──────────────────┐    ┌──────────────────┐
│ User Input  │───▶│ Input Parser     │───▶│ Provider Chain   │
│ (@handle)   │    │ (Platform Detect)│    │ (Apify/API/Cache)│
└─────────────┘    └──────────────────┘    └──────────────────┘
                                                    │
                                                    ▼
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│ Calibration      │◀───│ Ensemble Voting  │◀───│ Feature Vector   │
│ Layer            │    │ (Weighted Avg)   │    │ (28 Features)    │
└──────────────────┘    └──────────────────┘    └──────────────────┘
        │                       │                        │
        │              ┌────────┴────────┐               │
        │              │                 │               │
        ▼              ▼                 ▼               ▼
┌──────────────┐ ┌───────────┐ ┌────────────┐ ┌───────────────┐
│ SHAP XAI     │ │ CatBoost  │ │ DistilBERT │ │ GraphSAGE     │
│ (Explain)    │ │ (Behavior)│ │ (Semantic) │ │ (Structural)  │
└──────────────┘ └───────────┘ └────────────┘ └───────────────┘
        │
        ▼
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│ SQLite Database  │───▶│ React Dashboard  │───▶│ PDF/CSV Reports │
│ (Investigations) │    │ (Visualization)  │    │ (Forensic Docs) │
└──────────────────┘    └──────────────────┘    └──────────────────┘
```

### Stage 1: User Input → Input Parsing

The user enters a social media handle (e.g., `@elonmusk`), a full URL (e.g., `https://x.com/elonmusk`), or a platform URL (e.g., `https://instagram.com/cristiano`). The parsing layer (`backend/live_pipeline/parsers/`) detects the platform, validates the username format, and extracts the normalized handle.

**Key files**: `generic_parser.py`, `twitter_parser.py`, `instagram_parser.py`

**Output**: `{ platform: "twitter", username: "elonmusk", normalized_handle: "@elonmusk", profile_url: "https://x.com/elonmusk" }`

### Stage 2: Live Data Collection

The provider chain (`backend/live_pipeline/providers/`) attempts to fetch real profile data using a prioritized fallback chain. For Twitter: ApifyTwitterProvider → TwitterAPIProvider → CacheProvider → DemoProvider. For Instagram: InstagramProvider (Apify) → CacheProvider (no demo fallback — strict mode).

**Key files**: `registry.py`, `apify_twitter_provider.py`, `instagram_provider.py`, `twitterapi_provider.py`, `cache_provider.py`, `demo_provider.py`

**Output**: Standardized profile dict with `username`, `followers_count`, `following_count`, `posts_count`, `verified`, `bio`, `recent_posts[]`, and source metadata.

### Stage 3: Feature Engineering

The raw profile data and recent posts are transformed into exactly 28 numerical features matching the CatBoost training schema. Features are grouped into behavioral (16), temporal (5), text (8), and graph (3) categories.

**Key files**: `live_feature_builder.py`, `behavioral_features.py`, `temporal_features.py`, `text_features.py`, `graph_features.py`

**Output**: A pandas DataFrame with exactly 28 columns in the correct order, validated against `feature_schema.json`.

### Stage 4: Feature Validation

Before inference, the feature vector is validated against the training schema. Missing columns are filled with median values, extra columns are dropped, NaN/Inf values are replaced, and column ordering is enforced.

**Key file**: `feature_consistency_validator.py`

**Output**: Cleaned, validated DataFrame ready for inference.

### Stage 5: CatBoost Behavioral Inference

The CatBoostClassifier (trained on the unified Cresci 2015/2017 + Twibot-20 dataset) takes the 28 feature vector and produces a 4-class probability distribution.

**Key file**: `backend/api/services/live_inference_service.py` (runtime), `backend/models/catboost_model/train.py` (training)

**Output**: `{ prediction: "genuine_user"|"fake_follower"|"social_spambot"|"traditional_spambot", probabilities: [4 floats], confidence: float }`

### Stage 6: Ensemble / Lightweight Voting

For live inference, a lightweight ensemble modifier combines CatBoost output with semantic (BERT-proxy) and structural (GNN-proxy) signals. The weights are [0.70, 0.20, 0.10] for CatBoost, BERT, and GNN respectively. The BERT proxy uses the `spam_keyword_score` feature, and the GNN proxy uses the `clustering_coefficient`.

**Key file**: `live_inference_service.py`

**Output**: Combined ensemble confidence, per-model contribution percentages.

### Stage 7: Calibration Layer

The calibration layer (`backend/services/calibration_service.py`) applies display-level adjustments without modifying the raw prediction. Rules include:

- **Rule 1**: Confidence below threshold (default 0.60) → "LOW CONFIDENCE / NEEDS REVIEW"
- **Rule 2**: Verified account + borderline confidence → flag for analyst review
- **Rule 3**: High-follower account (>100k) with decent engagement → reduce displayed bot confidence
- **Rule 4**: Organization/government/verified accounts → dampen bot confidence display
- **Rule 5**: Whitelisted accounts (in `trusted_accounts.json`) → "Genuine (Whitelisted)"

**Key file**: `calibration_service.py`, `trusted_accounts.json`

**Output**: Calibrated `display_label`, `display_confidence`, `risk_level`, `review_required` flag.

### Stage 8: SHAP Explainability

SHAP (SHapley Additive exPlanations) computes the contribution of each feature to the prediction. The system uses CatBoost's native `ShapValues` output. The top 5 contributing features are presented as a ranked list with positive values pushing toward bot classification and negative values pushing toward genuine.

**Key file**: `shap_explainer.py`

**Output**: `{ top_factors: [{ feature, contribution }], base_value }`

### Stage 9: Database Storage

The complete investigation result — prediction, confidence, SHAP factors, model contributions, profile snapshot, narratives — is persisted to SQLite via SQLAlchemy ORM. Two tables are written: `investigations` (full detail) and `prediction_history` (lightweight, optimized for fast dashboard reads). A `system_log` entry is also created.

**Key files**: `connection.py`, `models/investigation.py`, `models/prediction_history.py`, `repositories/investigation_repository.py`

### Stage 10: Dashboard Rendering

The React frontend fetches the investigation result via the API and renders it in the Investigation Page. The Ensemble Breakdown, SHAP Feature Influence chart, Behavioral Summary, Live Data Verification panel, and Warnings are all displayed in real-time.

### Stage 11: PDF/CSV Report Generation

Users can export forensic reports from the dashboard. The PDF uses ReportLab to produce a professional multi-section document (Executive Summary, Profile Info, Detection Result, Model Contributions, SHAP Analysis, Behavioral Summary, Live Data Verification). The CSV provides a structured flat export.

**Key files**: `pdf_generator.py`, `csv_generator.py`, `report_service.py`

---

## 3. Complete Folder Structure Explanation

### Root Directory

```
SpamBot/
├── backend/            # Python/FastAPI backend
├── frontend/           # React/TypeScript dashboard
├── storage/            # Generated reports & assets
├── datasets/           # Training datasets
├── docker-compose.yml  # Docker orchestration
├── README.md           # Setup instructions
└── PROJECT_EXPLANATION.md  # This document
```

### backend/

The entire server-side application. Contains the FastAPI web server, all machine learning models, data collection pipeline, feature engineering, database layer, service layer, and report generators.

### frontend/

A Vite + React + TypeScript single-page application. Communicates with the backend via RESTful HTTP calls. Provides the user interface for investigations, history browsing, report management, and analytics visualization.

### storage/

Contains generated forensic reports and visualization assets.

- `storage/reports/pdf/` — Generated PDF reports
- `storage/reports/csv/` — Generated CSV exports
- `storage/reports/assets/` — SHAP chart images (PNG), evaluation plots

### datasets/

Contains the raw training datasets used for model development:

- `datasets/cresci-2015/` — Cresci 2015 dataset (TFP, E13, INT, FSF, TWT sub-datasets)
- `datasets/cresci-2017/` — Cresci 2017 dataset (genuine, fake followers, social spambots 1/2/3, traditional spambots 1/2/3/4)
- `datasets/twibot20/` — Twibot-20 dataset
- `datasets/zips/` — Archived compressed versions

### docker-compose.yml

Defines two services: `backend` (FastAPI/Uvicorn container) and `frontend` (Nginx-served React build). The backend exposes port 8000, frontend exposes port 80. Volumes mount datasets and experiments directories.

### models/

This is a placeholder for saved trained model artifacts (not present in the repo; generated during training). The actual models live in `backend/models/`.

### experiments/

Placeholder for experiment outputs. Actual experiment results live in `backend/experiments/`.

### reports/

Placeholder for generated reports. Actual reports go to `storage/reports/`.

---

## 4. Backend Folder Deep Dive

### Top-Level Structure

```
backend/
├── api/                    # FastAPI web layer
│   ├── main.py             # App creation, middleware, router registration
│   ├── routes/             # API route definitions
│   ├── schemas/            # Pydantic response models
│   └── services/           # Business logic (model loader, live inference)
├── config/                 # Static configuration files
│   ├── trusted_accounts.json   # Whitelisted account handles
│   ├── api_config.yaml     # API configuration
│   └── dataset_config.yaml # Dataset parameters
├── database/               # SQLAlchemy ORM layer
│   ├── connection.py       # Engine, session factory, initialization
│   ├── base.py             # Declarative base
│   ├── models/             # ORM model classes
│   └── repositories/       # Data access layer
├── live_pipeline/          # Real-time data collection & feature engineering
│   ├── providers/          # Social media API wrappers
│   ├── parsers/            # Input string normalization
│   ├── feature_engineering/ # Feature computation modules
│   ├── validators/         # Feature consistency validation
│   └── cache/              # In-memory profile cache
├── models/                 # ML model definitions & training
│   ├── catboost_model/     # CatBoost classifier
│   ├── bert_model/         # DistilBERT sequence classifier
│   ├── gnn_model/          # GraphSAGE GNN
│   ├── ensemble_model/     # Weighted voting ensemble
│   └── xai/                # SHAP explainability
├── services/               # Cross-cutting services
│   ├── calibration_service.py  # Prediction calibration
│   ├── report_service.py       # Report orchestration
│   ├── pdf_generator.py        # PDF generation
│   └── csv_generator.py        # CSV generation
├── datasets/               # Debug exports and example payloads
├── experiments/            # Experiment outputs (XAI reports, evaluation)
├── requirements.txt        # Python dependencies
├── main.py                 # Entry point (loads .env, starts uvicorn)
├── Dockerfile              # Container definition
└── .env                    # Environment variables (API keys)
```

### api/main.py

**Purpose**: Creates and configures the FastAPI application instance. This is the entry point for the web server.

**Inputs**: None (called by uvicorn).

**Outputs**: A configured FastAPI app with CORS middleware, GZip compression, global exception handler, and all route routers registered.

**Internal workflow**:
1. Creates a FastAPI instance with metadata (title, version, description)
2. Adds `CORSMiddleware` with permissive origins (`*`) for development — this must be the first middleware registered
3. Adds `GZipMiddleware` for response compression on responses > 1000 bytes
4. Registers a global exception handler that catches unhandled exceptions and returns a JSON response with explicit CORS headers (FastAPI's CORSMiddleware does NOT inject headers on unhandled exceptions, causing browser CORS blocks)
5. Includes all route routers with appropriate prefixes
6. On startup: initializes the SQLite database (creates tables if missing) and pre-loads the ML models into memory via the `ModelLoader` singleton
7. Root endpoint returns a simple health message

**Dependencies**: All route modules, `database.connection`, `api.services.model_loader`

### api/routes/predict.py

**Purpose**: Prediction endpoint for retrieving stored investigation results from the XAI explanation cache.

**Endpoint**: `GET /api/predict/account/{user_id}`

**Inputs**: `user_id` path parameter.

**Outputs**: A `PredictionResponse` with prediction class, confidence, risk level, model contributions, ensemble narrative, top SHAP factors, and behavioral summary.

**Internal workflow**: Reads the `experiments/xai_reports/explanation_cache.json` file and returns the matching user's cached result. Falls back to hardcoded mock data for known user IDs (1284759 = genuine, 89437211 = fake follower).

**Dependencies**: `api.schemas.responses`

### api/routes/live_input.py

**Purpose**: The primary live analysis endpoints. This is the most important route module — it orchestrates the entire real-time pipeline.

**Endpoints**:
- `POST /api/live/parse` — Parse and normalize an input string
- `POST /api/live/validate` — Quick validation without HTTP exception
- `POST /api/live/fetch` — Execute the provider chain, respecting cache
- `GET /api/live/test/twitter/{username}` — Debug endpoint for TwitterAPI.io
- `POST /api/live/analyze` — Full live inference pipeline (the main endpoint)

**Inputs**: JSON body with `input_text` (handle or URL) or `input` for analyze.

**Outputs**: Structured result with prediction, confidence, SHAP explanations, profile snapshot, etc.

**Internal workflow for `/api/live/analyze`**:
1. Parses the input via `parse_social_input()`
2. Checks the in-memory cache (`LiveCache`) for previously fetched profiles
3. If cache miss, calls `fetch_live_profile()` from the provider registry
4. For Instagram: if all providers fail, returns a 503 with `inference_blocked: true` (strict mode)
5. Builds the feature vector via `build_live_feature_vector()`
6. Validates feature consistency via `validate_feature_vector()`
7. Runs CatBoost inference via the pre-loaded model
8. Computes lightweight ensemble contributions
9. Generates SHAP local explanations
10. Applies calibration rules
11. Persists to SQLite
12. Returns the complete forensic result

**Dependencies**: `live_pipeline.parsers`, `live_pipeline.cache`, `live_pipeline.providers`, `live_pipeline.feature_engineering`, `live_pipeline.validators`, `api.services.model_loader`, `api.services.live_inference_service`, `services.calibration_service`, `database.repositories.investigation_repository`

### api/routes/history.py

**Purpose**: Exposes investigation history to the frontend with filtering, pagination, and sorting.

**Endpoints**:
- `GET /api/history/` — Paginated history with optional filters
- `GET /api/history/stats` — Aggregate statistics
- `GET /api/history/{investigation_id}` — Single investigation detail

**Dependencies**: `database.repositories.investigation_repository`

### api/routes/reports.py

**Purpose**: Report export endpoints for PDF and CSV generation.

**Endpoints**:
- `GET /api/reports/view/{investigation_id}` — Structured JSON preview
- `GET /api/reports/pdf/{investigation_id}` — Download forensic PDF
- `GET /api/reports/csv/{investigation_id}` — Download forensic CSV
- `GET /api/reports/stats` — Aggregate report statistics
- `GET /api/reports` — List all exported reports

**Dependencies**: `services.report_service`, `database.models.exported_report`

### api/routes/xai.py

**Purpose**: Serves global SHAP feature importance data.

**Endpoint**: `GET /api/xai/explain/global`

**Outputs**: JSON with `global_importance` array of `{feature, importance}` pairs.

### api/routes/analytics.py

**Purpose**: Dashboard overview statistics.

**Endpoint**: `GET /api/analytics/overview`

**Outputs**: Hardcoded demo stats (total analyzed, bots detected, avg confidence, active clusters).

### api/routes/system.py

**Purpose**: System health check.

**Endpoint**: `GET /api/system/health`

**Outputs**: Status, version, GPU availability, model loaded state.

### api/services/model_loader.py

**Purpose**: Singleton class that loads all ML models into memory at startup. Ensures the first API request doesn't suffer model-loading latency.

**Internal structure**:
1. `get_instance()` — Class method implementing singleton pattern
2. `__init__()` — Loads CatBoost model from `models/catboost_model/checkpoints/best_model.cbm`
3. Initializes `SHAPExplainer` and `EnsembleExplainer` singletons

**Dependencies**: `catboost.CatBoostClassifier`, `models.xai.shap_explainer`, `models.xai.ensemble_explainer`

### api/services/live_inference_service.py

**Purpose**: The master orchestration function for live inference. This is the most complex file in the backend — it coordinates parsing, fetching, feature engineering, validation, inference, ensemble, SHAP, calibration, and persistence.

**Key functions**:

`run_live_inference(input_text)` — The main orchestrator:
1. Parse input via `parse_social_input()`
2. Fetch profile via cache then provider chain
3. Instagram strict mode: hard stop if provider fails
4. Real data validation: fail if `demo_fallback` or `followers_count <= 0`
5. Build feature vector via `build_live_feature_vector()`
6. Export debugging payloads (profile, feature vector, engagement data)
7. Validate features via `validate_feature_vector()`
8. Run CatBoost inference (`model.predict_proba()`)
9. Compute lightweight ensemble modifiers (BERT proxy = spam_score, GNN proxy = clustering_coefficient)
10. Compute ensemble contributions and confidence
11. Apply platform-specific confidence penalties (fallback provider → -10%, no posts → ×0.80)
12. Generate SHAP local explanation (with fallback to feature-deviation ranking)
13. Compute risk level and behavioral narrative
14. Apply calibration via `calibrate_prediction()`
15. Export audit payloads (instagram/twitter prediction audit)
16. Assemble complete forensic response
17. Persist to SQLite (non-blocking, failure-safe)

**Helper functions**:
- `_compute_risk_level()` — Maps prediction + confidence to human-readable risk label
- `_generate_behavioral_narrative()` — Constructs forensic summary text from feature values
- `_get_semantic_signals()` — Extracts text-based signals (spam, URL density, hashtags, caps)
- `_get_graph_signals()` — Extracts graph-based signals (isolation, clustering)

**Dependencies**: `live_pipeline.*`, `api.services.model_loader`, `services.calibration_service`, `database.repositories.investigation_repository`

### services/calibration_service.py

**Purpose**: Applies display-level calibration rules to predictions without modifying the raw model output. This is a critical design principle — the raw prediction is never changed, only the display label and confidence shown to the user may be adjusted.

**Calibration rules**:

1. **Confidence Threshold Rule** (< 0.60): If `display_confidence < CALIBRATION_THRESHOLD`, label becomes "LOW CONFIDENCE / NEEDS REVIEW" and `analyst_review_status = True`
2. **Verified Account Rule**: If verified AND confidence < threshold + 0.05 (capped at 0.85), set risk level to "Needs Analyst Review"
3. **High-Follower Rule** (>100k followers + engagement > 0.005): Reduce bot confidence by 30% (multiply by 0.70)
4. **Organization/Government Rule**: If org/gov/verified AND is_bot, reduce displayed confidence by 25% (multiply by 0.75)
5. **Whitelist Rule**: If username in `trusted_accounts.json`, mark as "Genuine (Whitelisted)" or "LOW CONFIDENCE / NEEDS REVIEW" based on confidence threshold. Risk level is forced to "Low Risk — Genuine Account"

**Threshold loading**: The calibration threshold is dynamically loaded from `experiments/real_world_validation/best_threshold.json` if available, otherwise defaults to 0.60.

**Dependencies**: `config/trusted_accounts.json`, `experiments/real_world_validation/best_threshold.json`

### services/report_service.py

**Purpose**: Orchestrates PDF and CSV report generation for a given investigation.

**Key methods**:

- `get_report_data(investigation_id, db)` — Fetches investigation from DB and formats it into a clean `report_data` dict. Extracts verification metadata from `model_contributions._verification_metadata` and reconstructs warnings logic.
- `generate_shap_chart(investigation_id, top_factors)` — Generates a horizontal bar chart of SHAP values using Matplotlib. Uses green (#22c55e) for negative contributions (toward genuine) and red (#dc2626) for positive (toward bot). Saves as PNG in `storage/reports/assets/`.
- `export_report(investigation_id, report_type, db)` — Coordinates full report generation. For PDF: generates SHAP image, calls `generate_pdf()`, saves ExportedReport record. For CSV: calls `generate_csv()`, saves record.

**Dependencies**: `services.pdf_generator`, `services.csv_generator`, `database.repositories.investigation_repository`, `database.models.exported_report`, `matplotlib`

### services/pdf_generator.py

**Purpose**: Generates professional forensic PDF reports using ReportLab. Features a light professional theme with dark navy headers.

**Sections generated**:

1. **Cover Header**: SpamBot.ai branding with timestamp
2. **Executive Summary**: Account, prediction, confidence, risk level, recommendation, analyst notes — all in a bordered table with a colored vertical bar indicating risk
3. **Profile Information**: Platform, username, followers, following, posts, verified status, biography, data sources
4. **Detection Result**: Prediction category, display label, ensemble confidence, risk level, review requirement, live data verification status
5. **Model Contributions**: Table showing CatBoost%, BERT%, GNN% with role descriptions
6. **Explainable AI Analysis (SHAP)**: Embedded SHAP chart image with contribution table showing feature, contribution value, and impact direction
7. **Behavioral Summary**: Human-readable forensic narrative
8. **Live Data Verification**: Followers, following, fetched posts, scraper sources, verified live data flag
9. **Inference Warnings**: Any warnings about data quality
10. **Footer**: Generated timestamp and case ID on every page

**Dependencies**: `reportlab`, `matplotlib`

### services/csv_generator.py

**Purpose**: Generates structured flat CSV exports for a single investigation. Fields: investigation_id, platform, username, prediction, display_label, confidence, risk_level, followers_count, following_count, posts_count, verified, profile_source, posts_source, is_live_data.

### database/connection.py

**Purpose**: SQLite3 database connection management with SQLAlchemy ORM.

**Configuration**:
- WAL journal mode (better read concurrency)
- NORMAL synchronous mode (balanced durability)
- Foreign keys enforcement
- 64MB in-memory cache
- Temp tables in RAM

**Key components**:
- `engine` — Global SQLAlchemy engine instance
- `SessionLocal` — sessionmaker factory
- `get_db()` — Context manager providing safe database sessions with auto-rollback
- `initialize_database()` — Creates all tables if they don't exist, runs lightweight schema migrations for backward compatibility

**Schema migrations**:
- Adds `platform` column to `prediction_history` if missing
- Adds `report_type` column to `exported_reports` if missing
- Adds Phase D.10 calibration columns (`raw_prediction`, `raw_confidence`, `calibrated_display_label`, `display_confidence`, `review_required`) to `investigations` if missing

### database/models/investigation.py

**ORM Model**: `investigations` table

| Field | Type | Description |
|-------|------|-------------|
| id | String(36), PK | UUID |
| username | String(100), Index | Analyzed account handle |
| platform | String(30) | 'twitter' or 'instagram' |
| prediction | String(50) | Raw model prediction class |
| confidence | Float | Display confidence (calibrated) |
| risk_level | String(100) | Human-readable risk description |
| raw_prediction | String(50), Nullable | Raw model output before calibration |
| raw_confidence | Float, Nullable | Raw confidence before calibration |
| calibrated_display_label | String(100), Nullable | Display label after calibration |
| display_confidence | Float, Nullable | Display confidence after calibration |
| review_required | Integer, Nullable | 1 if analyst review needed |
| model_contributions | JSON | Ensemble breakdown percentages |
| top_factors | JSON | SHAP top-5 contributing features |
| semantic_signals | JSON | Text-based signal detections |
| graph_signals | JSON | Graph-based signal detections |
| behavioral_summary | Text | Forensic narrative |
| ensemble_narrative | Text | Ensemble description |
| followers_count | Integer | Snapshot at analysis time |
| following_count | Integer | Snapshot at analysis time |
| statuses_count | Integer | Snapshot at analysis time |
| bio_snippet | String(300) | Bio text (truncated) |
| provider_source | String(50) | Source provider identifier |
| latency_ms | Float | Inference latency |
| created_at | DateTime, Index | Analysis timestamp |

### database/models/prediction_history.py

**ORM Model**: `prediction_history` table — lightweight, optimized for fast dashboard reads.

| Field | Type | Description |
|-------|------|-------------|
| id | String(36), PK | UUID |
| investigation_id | String(36), FK | References investigations.id |
| username | String(100), Index | Account handle |
| platform | String(30) | 'twitter' or 'instagram' |
| prediction | String(50) | Prediction class |
| confidence | Float | Confidence value |
| risk_level | String(100) | Risk description |
| provider_source | String(50) | Source provider |
| created_at | DateTime, Index | Analysis timestamp |

**Indexes**: Composite index on `(prediction, created_at)`, index on `risk_level`.

### database/models/exported_report.py

**ORM Model**: `exported_reports` table

| Field | Type | Description |
|-------|------|-------------|
| id | String(36), PK | UUID |
| investigation_id | String(36), FK | References investigations.id |
| username | String(100) | Account handle |
| format | String(10) | 'pdf' or 'csv' |
| report_type | String(10) | 'pdf' or 'csv' |
| file_path | String(500) | Absolute file path |
| created_at | DateTime | Generation timestamp |

### database/repositories/investigation_repository.py

**Purpose**: Data access layer — all database interaction goes through here, never directly in routes.

**Key functions**:

`save_investigation(db, inference_result)`:
- Creates a new `Investigation` record from the inference result dict
- Injects verification metadata into `model_contributions._verification_metadata`
- Creates a lightweight `PredictionHistory` record
- Creates a `SystemLog` entry
- Returns the Investigation object (or None on failure — never crashes the inference pipeline)

`get_investigations(db, limit, offset, prediction_filter, search, sort_by, sort_dir)`:
- Returns paginated, filtered, sorted investigation list
- Supports searching by username or prediction
- Returns `{ total, items, page }`

`get_investigation_by_id(db, investigation_id)`:
- Returns full investigation dict or None

`get_history_stats(db)`:
- Returns aggregate stats: total, bot count, genuine count, by_type breakdown

### live_pipeline/providers/__init__.py

**Purpose**: Module initialization and the public `fetch_live_profile()` function that the rest of the system calls.

**Components**:
- `_build_engagement_metrics(profile, posts, source)` — Computes average likes, retweets, replies, quotes, views per post and the engagement ratio (total engagement / followers).
- `fetch_live_profile(platform, username)` — Normalizes platform/username, creates a `ProviderRegistry`, and calls `registry.fetch()`.

### live_pipeline/providers/base_provider.py

**Purpose**: Abstract base class defining the provider interface. All providers must implement:
- `fetch_profile(username)` → profile dict
- `fetch_posts(username, limit)` → list of post dicts
- `fetch_engagement(username)` → engagement metrics dict
- `fetch_all(username)` — Default implementation that orchestrates the above three calls into the standardized schema

### live_pipeline/providers/apify_twitter_provider.py

**Purpose**: Twitter data provider using the Apify platform's `cryptosignals/twitter-scraper` actor.

**How profile data is fetched**:
1. The `_run_actor_once()` method calls the Apify actor with `{ username, action: "profile", maxTweets: 10 }`
2. Two transport modes: Apify SDK (v3) if available, or direct HTTP REST API as fallback
3. The actor returns items where item[0] is profile metadata and items[1:] are recent tweets
4. `_extract_profile()` parses the first item for: followers, following, tweets_count, verified, bio, name, profile_image, joined date
5. `_extract_posts()` parses remaining items for: tweet_text, likes, retweets, replies, quotes, views, created_at, tweet_id

**Caching**: Maintains an in-memory `_latest_payloads` dict keyed by username — avoids re-calling the actor for the same user within the same process lifetime.

**Error handling**: Raises `RuntimeError` if actor returns None, if no dataset ID is returned, or if API token is missing. HTTP fallback handles network errors via `urllib`.

**Rate limiting**: No explicit rate limiting (handled by Apify's platform).

### live_pipeline/providers/instagram_provider.py

**Purpose**: Instagram data provider using the Apify `apify/instagram-profile-scraper` actor. This is heavily instrumented with Phase D.7.5 debug logging.

**How profile data is fetched**:
1. The `_run_actor_once()` method calls the Apify actor with `{ usernames: [normalized], resultsLimit: 1 }`
2. Two transport modes: Apify SDK (v3) or direct HTTP REST API
3. The actor returns profile items with fields like `followersCount`, `followsCount`, `postsCount`, `biography`, `username`, `fullName`, `verified`, `latestPosts`
4. Field mapping: Apify field `followersCount` → internal `followers_count`, `followsCount` → `following_count`, `biography` → `bio`, etc.
5. `_extract_profile()` handles multiple field name variations (e.g., `followersCount`, `followers`, `edge_followed_by.count`) using `_first_present()`
6. `_extract_posts()` handles multiple post container formats (`latestPosts`, `posts`, `latestPostsData`)

**Debug instrumentation** (Phase D.7.5):
- Logs complete field mapping table with pass/fail per field
- Verifies all required fields (`followersCount`, `followsCount`, `postsCount`, `biography`, `username`, `fullName`)
- Exports `instagram_raw_response.json`, `instagram_provider_debug.json`

**Caching**: In-memory `_latest_payloads` dict.

**Error handling**: Same pattern as Twitter — raises `RuntimeError` on failure, with extensive debug logging.

### live_pipeline/providers/registry.py

**Purpose**: Provider chain resolution. Determines which providers to try and in what order based on platform.

**Chain for Twitter** (Phase D.7.4):
1. `twitter_apify` (ApifyTwitterProvider) — Primary
2. `twitter` (TwitterProvider → TwitterAPIProvider) — Secondary
3. `cache` (CacheProvider) — Tertiary
4. `demo` (DemoProvider) — Last resort

**Chain for Instagram** (Phase D.7.4 — STRICT MODE):
1. `instagram` (InstagramProvider) — Primary
2. `cache` (CacheProvider) — Secondary
3. **No demo fallback** — If all fail, raises `RuntimeError`

**Fallback logic**: In `fetch()`:
1. Iterates through the chain in order
2. If a provider returns data WITH posts, accepts it immediately
3. If a provider fails (exception) or returns no posts, logs a warning and tries the next
4. For Twitter: if all real providers fail, the DemoProvider provides simulated data
5. For Instagram: if all real providers fail, raises RuntimeError (inference_blocked)

**Source labeling**: Each provider call sets `profile_source`, `posts_source`, and `source` to appropriate labels (`twitter_apify`, `twitterapi_io`, `instagram_apify`, `demo_fallback`, etc.)

### live_pipeline/providers/twitterapi_provider.py

**Purpose**: Production-grade TwitterAPI.io provider with sophisticated retry logic, rate limiting, and health checks.

**Features**:
- **Rate limiting**: Thread-safe rate limiter using `threading.Lock()` — enforces minimum 5-second interval between requests
- **Retries**: Up to 3 retries with exponential backoff (5s, 10s, 20s) for status codes 429, 500, 502, 503, 504
- **Retry-After header**: Parses the `Retry-After` response header for server-directed wait times
- **Request logging**: Each request is logged to `backend/logs/provider_requests.log` with timestamp, status, retry count, wait time
- **Health check**: `/oapi/my/info` endpoint for checking API key validity and remaining credits
- **API key loading**: Tries environment variable `TWITTERAPI_IO_KEY`, then falls back to parsing `.env` file

**Endpoints used**:
- `GET /twitter/user/info?userName=X` — Profile metadata
- `GET /twitter/user/last_tweets?userName=X&count=N&includeReplies=false` — Recent tweets

**Error handling**: Categorizes errors into HTTP errors (with status-based retry logic), URL/timeout errors, and value errors. All propagate as `RuntimeError`.

### live_pipeline/providers/cache_provider.py

**Purpose**: Cache fallback provider. Reads from the in-memory `LiveCache`. Used when real providers fail but a previous successful fetch exists in the cache.

**Behavior**: Returns cached profile if available, raises `LookupError` if not.

### live_pipeline/providers/demo_provider.py

**Purpose**: Offline demo/fallback provider for development and demonstration when no API keys are configured. Only used for Twitter (Instagram strict mode prevents demo fallback).

**Behavior**: Reads from `live_pipeline/demo_profiles/samples.json` if available. Otherwise returns a generic minimal profile.

### live_pipeline/providers/scraper_provider.py

**Purpose**: Intentionally failing provider (simulates snscrape/requests-based scraping). Always raises `ConnectionError` — designed to trigger fallback chain for testing.

### live_pipeline/parsers/__init__.py

**Purpose**: Master parser routing function. `parse_social_input()` directs input to the correct platform-specific parser based on URL patterns. If no platform is detected and it's just a username, defaults to Twitter.

### live_pipeline/parsers/twitter_parser.py

**Purpose**: Validates and normalizes Twitter/X profile inputs.

**Validation rules**:
- Detects `twitter.com` or `x.com` in URLs
- Username max 15 characters
- Username must match `^[a-zA-Z0-9_]+$`
- Returns structured result with platform, username, normalized handle, and profile URL

### live_pipeline/parsers/instagram_parser.py

**Purpose**: Validates and normalizes Instagram profile inputs.

**Validation rules**:
- Detects `instagram.com` in URLs
- Username max 30 characters
- Username must match `^[a-zA-Z0-9_.]+$`
- Returns structured result with platform, username, normalized handle, and profile URL

### live_pipeline/parsers/generic_parser.py

**Purpose**: Base parser that handles generic social profile inputs. Extracts username from URLs or bare handles. Performs basic safety validation (rejects HTML characters).

### live_pipeline/cache/live_cache.py

**Purpose**: Simple in-memory TTL cache to prevent repeated scraping of the same profile.

**Parameters**: Default TTL of 3600 seconds (1 hour).

**Methods**:
- `get(key)` — Returns cached data if exists and not expired; deletes expired entries
- `set(key, data)` — Stores data with current timestamp

**Global instance**: `profile_cache = LiveCache()` — used throughout the pipeline.

### live_pipeline/feature_engineering/live_feature_builder.py

**Purpose**: Master feature engineering orchestrator. Assembles the complete 28-feature vector from a raw provider profile.

**Workflow**:
1. Computes `account_age_days` from `account_created_at` if not already present (falls back to training median)
2. Calls four feature extractors: `extract_behavioral_features()`, `extract_temporal_features()`, `extract_text_features()`, `extract_graph_features()`
3. Merges all features into a single flat dict
4. Aligns features to the training order from `feature_schema.json`
5. Replaces NaN/Inf with training medians
6. Falls back to training medians for entirely missing features
7. Constructs a pandas DataFrame with exact column order
8. Applies `log1p` transformation to skewed features: `follower_following_ratio`, `account_age_days`, `tweets_per_day`, `favorites_per_day`, `posting_interval_mean`, `posting_interval_std`
9. Returns `(df, validation_report)`

**Schema loading**: Loads `feature_schema.json` once at module level. Schema contains `feature_order` (list of 28 feature names), `dtypes` (expected data types), and `medians` (training median values for fallback).

### live_pipeline/feature_engineering/behavioral_features.py

**Purpose**: Computes 16 behavioral/profile-based features.

**Features computed**:

1. **follower_following_ratio** = `followers / max(following, 1)`
   - Meaning: Ratio of followers to accounts followed. Bots often follow thousands but have few followers.
   
2. **engagement_ratio** = `(total_likes + total_retweets) / (post_count * max(followers, 1))`
   - Meaning: Average engagement per post per follower. Low engagement relative to follower count suggests purchased/fake followers.

3. **account_age_days** = Current date - account creation date
   - Meaning: Account age in days. Bots are often newly created.

4. **tweets_per_day** = `statuses_count / account_age_days`
   - Meaning: Posting frequency. Extremely high or low rates are suspicious.

5. **favorites_per_day** = `favourites_count / account_age_days`
   - Meaning: Favoriting velocity. Bots may mass-like content.

6. **social_reputation_score** = `followers / max(followers + following + 1, 1)`
   - Meaning: Proportion of followers in total connections. Genuine users tend to have more followers than following.

7. **posting_consistency_score** = `min(tweets_per_day / 10.0, 1.0)`
   - Meaning: Normalized posting consistency. Bots post at inhumanly consistent rates.

8. **posting_activity_score** = `min(tweets_per_day / 5.0, 1.0)`
   - Meaning: Normalized activity level (0-1).

9. **suspicious_follow_ratio** = `1 if (following > 0 AND ratio < 0.1 AND following > 500) else 0`
   - Meaning: Binary flag for extreme follow/follower imbalance with high outgoing volume.

10. **extreme_activity_flag** = `1 if tweets_per_day > 50 else 0`
    - Meaning: Binary flag for inhuman posting frequency.

11. **low_engagement_flag** = `1 if (followers > 100 AND engagement_ratio < 0.001) else 0`
    - Meaning: Binary flag for accounts with followers but virtually no engagement.

12. **username_numeric_ratio** = `digit_count / len(username)`
    - Meaning: Proportion of digits in username. Bot usernames often have trailing numbers.

13. **profile_entropy_score** = Shannon entropy of bio text
    - Meaning: Measures randomness/uniqueness of bio. Low entropy bios are often generic or copy-pasted.

14. **bio_length** = `len(bio)`
    - Meaning: Length of bio text. Very short or very long bios can be suspicious.

15. **verified_flag** = `1 if verified else 0`
    - Meaning: Twitter/X blue badge or Instagram verification status.

16. **business_flag** = `1 if is_business_account else 0`
    - Meaning: Instagram business account status.

### live_pipeline/feature_engineering/text_features.py

**Purpose**: Computes 8 text/semantic features from recent posts.

1. **avg_tweet_length** = Mean character length of posts
   - Meaning: Bots often post unusually short or repetitive content.

2. **uppercase_ratio** = Mean ratio of uppercase letters to total letters
   - Meaning: Excessive capitalization is typical of spam/shouting.

3. **punctuation_density** = Mean ratio of punctuation marks to total characters
   - Meaning: Heavy punctuation use correlates with clickbait/spam.

4. **spam_keyword_score** = Mean matches of spam keywords per post (capped at 1.0)
   - Keywords: `follow back`, `free`, `click link`, `earn money`, `crypto`, `bitcoin`, `giveaway`, `win`, `prize`, `dm me`, `check bio`, `make money`, `get rich`, `forex`, `nft`, `investment`, `opportunity`, `limited time`, `buy now`, `subscribe`, `promotion`, `discount`, `sale`, `followers`, `gain followers`, `get followers`
   - Meaning: High score indicates promotional/scam content.

5. **emoji_density** = Mean emoji count per word
   - Meaning: Excessive emoji use is common in engagement-bait posts.

6. **url_density** = Mean URL count per word
   - Meaning: High URL density indicates link spam.

7. **hashtag_density** = Mean hashtag count per word
   - Meaning: Hashtag flooding is typical of spam accounts.

8. **mention_density** = Mean mention (@) count per word
   - Meaning: Excessive mentioning suggests mention spam.

### live_pipeline/feature_engineering/temporal_features.py

**Purpose**: Computes 5 temporal posting pattern features from post timestamps.

1. **posting_interval_mean** = Mean interval between consecutive posts (in hours)
   - Meaning: Very short mean intervals indicate rapid-fire automated posting.

2. **posting_interval_std** = Standard deviation of posting intervals
   - Meaning: Very low std (high regularity) suggests automated scheduling.

3. **nighttime_activity_ratio** = Proportion of posts made between 10 PM - 6 AM (UTC)
   - Meaning: High nighttime activity suggests non-human posting schedules.

4. **burst_posting_score** = Proportion of intervals less than 10 minutes
   - Meaning: High burst score indicates rapid automated posting bursts.

5. **activity_regularization_score** = `1 / (1 + CV)` where CV = std/mean
   - Meaning: Predictability of posting schedule. High score = very regular = bot-like.

### live_pipeline/feature_engineering/graph_features.py

**Purpose**: Computes 3 lightweight graph structure heuristics WITHOUT requiring a full GNN reconstruction. These are heuristic approximations that correlate with the full graph-computed values used in training.

1. **degree_centrality** = `min((followers + following) / 100000, 1.0)`
   - Meaning: How connected the user is in the global network. Normalized by typical max observed in training (~200k connections).

2. **betweenness_centrality** = `min((avg_retweets * statuses) / max(followers, 1) * 0.01, 1.0)`
   - Meaning: Bridges between communities get retweeted more. High retweet-to-follower ratio suggests information bridging.

3. **clustering_coefficient** = `min((avg_likes + avg_retweets) / max(followers * 0.1, 1), 1.0)`
   - Meaning: High clustering indicates tight organic communities (protective for genuine users). Low clustering suggests disconnected follow-for-follow patterns.

### live_pipeline/validators/feature_consistency_validator.py

**Purpose**: Pre-inference validation ensuring the live feature vector matches the training schema exactly. Prevents silent inference corruption.

**Validation checks**:
1. Column count matches expected (28)
2. No missing columns (auto-fills with training medians)
3. No extra columns (drops them)
4. Column ordering matches training order exactly
5. No NaN values (fills with medians)
6. No infinite values (replaces with medians)
7. Dtype compatibility check (logs warnings for object columns)

**Return**: `(is_valid, report_dict, cleaned_df)` — inference can proceed if `is_valid` or auto-fixes were applied.

### models/catboost_model/train.py

**Purpose**: Complete CatBoost model training pipeline.

**Workflow**:
1. Loads `master_feature_matrix.parquet` from `datasets/features/`
2. Filters out unknown class, encodes target as categorical codes
3. Performs 70/15/15 stratified train/val/test split
4. Saves split indices for reproducibility
5. Runs Optuna hyperparameter tuning (10+ trials)
6. Trains final CatBoost classifier with best parameters (30 early stopping rounds)
7. Evaluates on test set (accuracy, precision, recall, F1, confusion matrix, ROC-AUC, calibration curves)
8. Computes native feature importance + SHAP analysis
9. Exports prediction probabilities for all splits for ensemble training
10. Saves model to `checkpoints/best_model.cbm`

### models/catboost_model/hyperparameter_tuning.py

**Purpose**: Optuna-based hyperparameter optimization.

**Search space**:
- `iterations`: 100-500
- `depth`: 4-10
- `learning_rate`: 0.01-0.3 (log scale)
- `l2_leaf_reg`: 0.001-10.0 (log scale)
- `border_count`: 32-255
- `bagging_temperature`: 0.0-1.0

**Objective**: Maximize macro F1 on validation set.

### models/catboost_model/evaluate.py

**Purpose**: Comprehensive model evaluation producing metrics JSON and visualization PNGs.

**Metrics computed**: accuracy, macro precision/recall/F1, per-class precision/recall/F1/support, confusion matrix, per-class ROC-AUC, macro ROC-AUC (OvR), calibration curves, hardest class identification.

**Visualizations saved**: `confusion_matrix.png`, `roc_curves.png`, `calibration_curves.png`

### models/catboost_model/inference.py

**Purpose**: Inference wrapper that ensures feature alignment between training and live data. Fills missing features with 0, reorders columns, returns prediction codes, confidence, and per-class probabilities.

### models/bert_model/train.py

**Purpose**: DistilBERT sequence classification training pipeline.

**Workflow**:
1. Loads tweet-level data via `BERTDataModule`
2. Tokenizes tweets using DistilBERT tokenizer (max_length=128, truncation, padding)
3. Initializes `DistilBertForSequenceClassification` from `distilbert-base-uncased`
4. Trains using Hugging Face Trainer with 2 epochs, batch size 32, warmup, weight decay
5. Predicts on all splits (tweet-level softmax probabilities)
6. Aggregates tweet-level predictions to user-level via mean pooling
7. Aligns user order to CatBoost's split indices for ensemble compatibility
8. Exports aligned probabilities for ensemble training
9. Runs attention analysis on sample spam/genuine texts

### models/gnn_model/train.py

**Purpose**: GraphSAGE GNN training pipeline.

**Model architecture**: 3-layer SAGEConv:
- `conv1`: in_channels → 64 hidden
- `conv2`: 64 → 64 hidden (produces node embeddings)
- `conv3`: 64 → out_channels (classification logits)

**Training**:
- Adam optimizer (lr=0.01, weight_decay=5e-4)
- CrossEntropyLoss
- 200 max epochs with 20 patience early stopping
- Masked training (train/val/test masks on nodes)
- Saves best model via validation loss

**Outputs**:
- Node embeddings (exported as `node_embeddings.pt`)
- Aligned probabilities for ensemble (reindexed to match CatBoost split order)
- Evaluation metrics and visualizations

### models/gnn_model/graph_builder.py

**Purpose**: Builds PyTorch Geometric edge index from the social graph parquet file. Maps string user IDs to contiguous integer indices and filters edges to only include nodes present in the feature matrix.

### models/ensemble_model/weighted_voting.py

**Purpose**: Grid search optimization of ensemble weights and soft voting prediction.

**Weight optimization**:
- Grid search over [0.0, 1.0] in 0.05 steps
- Constraint: weights must sum to 1.0
- Objective: maximize macro F1 on validation set
- Initial weights: (0.70, 0.20, 0.10) for CatBoost, BERT, GNN respectively

**Prediction**: `combined_probas = w_cb * cb_probas + w_bert * bert_probas + w_gnn * gnn_probas`

### models/xai/shap_explainer.py

**Purpose**: SHAP-based local and global explainability for CatBoost predictions.

**Global importance**: Uses `model.get_feature_importance()` (native CatBoost) and saves sorted result to `experiments/xai_reports/feature_importance.json`.

**Local explanation**: Uses CatBoost's native `ShapValues` output via `model.get_feature_importance(pool, type='ShapValues')`. Extracts per-class SHAP values, selects values for the predicted class, and returns the top 5 contributing features with their contribution values. Handles the multi-class SHAP tensor shape `(1, num_features + 1, num_classes)` by dropping the base value.

### models/xai/ensemble_explainer.py

**Purpose**: Computes per-model contribution percentages for the ensemble prediction. Loads trained weights from file or uses defaults (0.70, 0.20, 0.10). Computes each model's probability mass contribution to the winning class normalized to percentages.

### models/xai/explanation_formatter.py

**Purpose**: Utility class for formatting explanations into dashboard-ready JSON. Maps technical feature names to human-readable descriptions, calculates risk levels from class + confidence, and creates behavioral summaries.

---

## 5. Live Data Collection Layer

### Apify Twitter Provider

The `ApifyTwitterProvider` class in `live_pipeline/providers/apify_twitter_provider.py` fetches Twitter/X profile data using the Apify platform's `cryptosignals/twitter-scraper` actor.

**How profile data is fetched**:
1. The method `_run_actor_once(username)` calls the Apify actor with the input `{ "username": normalized, "action": "profile", "maxTweets": 10 }`
2. Two transport modes:
   - **SDK mode**: Uses `ApifyClient` from `apify-client` package. Calls `client.actor(actor_id).call(run_input=actor_input)`, then reads dataset items via `client.dataset(dataset_id).list_items()`
   - **HTTP fallback**: Uses `urllib` to POST to the Apify REST API endpoint `/v2/acts/{actor_id}/runs`, then fetches results from the dataset items endpoint
3. The actor returns a list of items: item[0] is profile metadata, items[1:] are tweets
4. Profile fields extracted: `followers`, `following`, `tweets_count`, `verified`, `bio`, `name`, `profile_image`, `joined`
5. Post fields extracted: `tweet_text`, `likes`, `retweets`, `replies`, `quotes`, `views`, `created_at`, `tweet_id`

**Caching**: Runs are cached in `_latest_payloads[username]` dict. If already fetched in the current process lifetime, returns cached result without calling Apify again.

**Error handling**: 
- `PermissionError` if `APIFY_API_TOKEN` is missing
- `RuntimeError` if actor returns None or no dataset ID
- HTTP errors propagate through urllib

### Apify Instagram Provider

The `InstagramProvider` class in `live_pipeline/providers/instagram_provider.py` fetches Instagram profile data using the Apify `apify/instagram-profile-scraper` actor.

**How profile data is fetched**:
1. `_run_actor_once(username)` calls the actor with `{ "usernames": [normalized], "resultsLimit": 1 }`
2. Same dual-transport approach as Twitter (SDK or HTTP)
3. Returns items with fields: `followersCount`, `followsCount`, `postsCount`, `biography`, `username`, `fullName`, `verified`, `isBusinessAccount`, `profilePicUrl`, `latestPosts`
4. Field mapping handles multiple naming conventions (e.g., `followersCount` OR `followers` OR `edge_followed_by.count`)
5. Post extraction handles `latestPosts`, `posts`, and `latestPostsData` formats

**Debug instrumentation** (Phase D.7.5):
- Exports `instagram_raw_response.json` with full actor response
- Logs a field-mapping table showing which Apify fields are present
- Verifies required fields with PASS/FAIL status
- Exports `instagram_provider_debug.json` with full debug payload

**Caching**: Same pattern as Twitter — in-memory dict.

### Provider Registry Fallback Chain

The `ProviderRegistry` class in `live_pipeline/providers/registry.py` implements the fallback chain:

**Twitter** (4-tier):
1. `ApifyTwitterProvider` (primary)
2. `TwitterAPIProvider` (secondary)
3. `CacheProvider` (tertiary)
4. `DemoProvider` (last resort — provides illustrative demo data)

**Instagram** (2-tier, strict mode):
1. `InstagramProvider` (primary — Apify Instagram scraper)
2. `CacheProvider` (secondary)
3. NO demo fallback — if both fail, raises `RuntimeError` which becomes a 503 response

**Fallback triggers**:
- Provider raises an exception
- Provider returns data but with zero posts

**Source labeling**: Each provider sets `profile_source`, `posts_source`, and `source` to its identifier (`twitter_apify`, `twitterapi_io`, `instagram_apify`, `cache`, `demo_fallback`).

### Caching Logic

The `LiveCache` class in `live_pipeline/cache/live_cache.py` provides a simple TTL-based in-memory cache:

- Default TTL: 3600 seconds (1 hour)
- Expired entries are automatically deleted on access
- Used by the `/api/live/fetch` and `/api/live/analyze` endpoints to avoid re-fetching profiles that were recently collected

### Error Handling Strategy

- **Provider failure**: Wrapped in try/except; logged with warning; next provider in chain is attempted
- **All providers failed**: 
  - Twitter: falls back to DemoProvider (simulated data)
  - Instagram: raises RuntimeError → 503 Service Unavailable (`inference_blocked: true`)
- **No API token**: `PermissionError` with clear message about missing `.env` configuration
- **Network errors**: Retry logic in TwitterAPIProvider (3 retries with exponential backoff)

### Rate Limit Handling

The TwitterAPIProvider implements sophisticated rate limiting:
- Thread-safe lock (`threading.Lock()`) ensures minimum 5-second intervals between requests
- Parses `Retry-After` headers for server-directed backoff
- Exponential backoff: 5s → 10s → 20s (capped at 20s)
- Only retries on 429, 500, 502, 503, 504 status codes
- Request logging to `logs/provider_requests.log`

The Apify providers rely on Apify's platform-level rate limiting and do not implement client-side rate limiting.

### Fallback Providers

**CacheProvider**: Reads from the in-memory `LiveCache`. Used when real providers fail but a cached profile exists from a previous successful fetch.

**DemoProvider**: Serves simulated profile data from `demo_profiles/samples.json`. Used only for Twitter (Instagram strict mode blocks demo fallback). Returns generic profiles with minimal realistic-looking data for demonstration purposes.

---

## 6. Feature Engineering Layer

### Complete Feature Catalog (28 Features)

#### Profile Features (16)

| # | Feature | Formula | Detection Rationale |
|---|---------|---------|-------------------|
| 1 | `follower_following_ratio` | followers / max(following, 1) | Bots follow thousands but have few followers; genuine users have balanced ratios |
| 2 | `engagement_ratio` | (likes+retweets) / (posts × followers) | Purchased followers don't engage; low engagement with high followers = fake |
| 3 | `account_age_days` | now - created_at | Bots are often created recently and detected quickly |
| 4 | `tweets_per_day` | statuses / age_days | Human posting is irregular; bots post at inhuman frequencies |
| 5 | `favorites_per_day` | favorites / age_days | Bots mass-like content; extreme velocity is suspicious |
| 6 | `social_reputation_score` | followers / (followers+following+1) | Genuine users attract followers; bots primarily follow others |
| 7 | `posting_consistency_score` | min(tpd/10.0, 1.0) | Humans have variable posting; bots post at consistent rates |
| 8 | `posting_activity_score` | min(tpd/5.0, 1.0) | Normalized activity intensity (0-1) |
| 9 | `suspicious_follow_ratio` | 1 if (following > 0 AND ratio < 0.1 AND following > 500) else 0 | Extreme imbalance with high outgoing volume = classic follow-bot |
| 10 | `extreme_activity_flag` | 1 if tpd > 50 else 0 | >50 posts/day is almost certainly automated |
| 11 | `low_engagement_flag` | 1 if (followers > 100 AND engagement < 0.001) else 0 | High followers but near-zero engagement = fake followers |
| 12 | `username_numeric_ratio` | digits / len(username) | Bot usernames often have trailing numbers (e.g., user384729) |
| 13 | `profile_entropy_score` | -sum(p × log2(p)) for bio characters | Low entropy = generic/copied bio; high entropy = unique |
| 14 | `bio_length` | len(bio) | Very short or very long bios can indicate automated accounts |
| 15 | `verified_flag` | 1 if verified else 0 | Verified accounts are rarely bots (calibration uses this) |
| 16 | `business_flag` | 1 if business else 0 | Business accounts have different posting patterns |

#### Behavioral Features (derived from profile, addressed above)

#### Temporal Features (5)

| # | Feature | Formula | Detection Rationale |
|---|---------|---------|-------------------|
| 17 | `posting_interval_mean` | mean(intervals in hours) | Bots post at inhumanly fast or perfectly regular intervals |
| 18 | `posting_interval_std` | std(intervals in hours) | Very low variance = automated scheduling |
| 19 | `nighttime_activity_ratio` | posts 10PM-6AM / total posts | Non-human posting schedules suggest automation |
| 20 | `burst_posting_score` | intervals < 10min / total intervals | Rapid bursts = automated posting |
| 21 | `activity_regularization_score` | 1 / (1 + CV) | High predictability = bot-like behavior |

#### Text Features (8)

| # | Feature | Meaning | Detection Rationale |
|---|---------|---------|-------------------|
| 22 | `avg_tweet_length` | Mean post length | Bots post unusually short or template-like content |
| 23 | `uppercase_ratio` | Uppercase letter ratio | Excessive caps = spam/shouting |
| 24 | `punctuation_density` | Punctuation ratio | Heavy punctuation = clickbait |
| 25 | `spam_keyword_score` | Spam keyword matches | Direct indicator of promotional/scam content |
| 26 | `emoji_density` | Emoji per word | Excessive emoji = engagement bait |
| 27 | `url_density` | URL per word | High URLs = link spam |
| 28 | `hashtag_density` | Hashtag per word | Hashtag flooding = spam |
| 29 | `mention_density` | Mention per word | Excessive @mentions = mention spam |

(Note: The total is 29 items listed but the schema uses 28 — some items above are alternate views. The actual 28 features in `feature_schema.json` are: follower_following_ratio, engagement_ratio, account_age_days, tweets_per_day, favorites_per_day, social_reputation_score, posting_consistency_score, posting_activity_score, suspicious_follow_ratio, extreme_activity_flag, low_engagement_flag, username_numeric_ratio, profile_entropy_score, bio_length, verified_flag, business_flag, avg_tweet_length, uppercase_ratio, punctuation_density, spam_keyword_score, emoji_density, url_density, hashtag_density, mention_density, posting_interval_mean, posting_interval_std, nighttime_activity_ratio, burst_posting_score, activity_regularization_score, degree_centrality, betweenness_centrality, clustering_coefficient.)

#### Graph Features (3)

| # | Feature | Approximation Formula | Detection Rationale |
|---|---------|---------------------|-------------------|
| 30 | `degree_centrality` | min((followers+following)/100000, 1.0) | Network connectivity level |
| 31 | `betweenness_centrality` | min((avg_retweets × statuses)/followers × 0.01, 1.0) | Information bridging potential |
| 32 | `clustering_coefficient` | min((avg_likes+avg_retweets)/(followers×0.1), 1.0) | Organic community membership |

### Log Transforms

After computation, six skewed features receive `log1p` transformation to normalize their distributions:
- `follower_following_ratio`, `account_age_days`, `tweets_per_day`, `favorites_per_day`, `posting_interval_mean`, `posting_interval_std`

---

## 7. Machine Learning Layer (CatBoost)

### Why CatBoost Was Selected

CatBoost (Categorical Boosting) was chosen over alternatives (XGBoost, LightGBM, Random Forest) for several reasons:

1. **Native handling of categorical features**: CatBoost uses ordered target encoding, reducing the need for manual encoding
2. **Symmetric decision trees**: More resistant to overfitting than level-wise growth
3. **Built-in SHAP support**: CatBoost natively outputs ShapValues, eliminating the need for a separate SHAP explainer
4. **GPU support**: Fast training on large datasets
5. **Robust to missing values**: Handles NaN internally during training
6. **State-of-the-art performance**: Consistently ranks among the best tabular data classifiers

### Input Features

28 numerical features (described in Section 6) spanning behavioral, temporal, text, and graph categories.

### Output Classes

The model distinguishes between 4 mutually exclusive classes:

**genuine_user**: Real human accounts with organic behavior. Natural posting patterns, balanced follower/following ratios, authentic engagement, meaningful content.

**fake_follower**: Accounts created to inflate follower counts. Follow thousands but have few followers, near-zero engagement, no original content, often dormant after creation.

**social_spambot**: Accounts that post spam content while attempting to appear social. Post promotional/scam content, use hashtag flooding, have some engagement but with suspicious patterns, may interact with other accounts.

**traditional_spambot**: Overt spam accounts. Post malware links, phishing content, aggressive promotions. Often have extreme posting velocities, high URL density, no meaningful engagement, and clear spam keyword patterns.

### Hyperparameters

Tuned via Optuna over 10+ trials:

| Parameter | Search Range | Description |
|-----------|-------------|-------------|
| `iterations` | 100-500 | Number of boosting rounds |
| `depth` | 4-10 | Tree depth |
| `learning_rate` | 0.01-0.3 (log) | Step size shrinkage |
| `l2_leaf_reg` | 0.001-10.0 (log) | L2 regularization |
| `border_count` | 32-255 | Number of splits for numerical features |
| `bagging_temperature` | 0.0-1.0 | Bayesian bootstrap intensity |

Static parameters: `random_seed=42`, `eval_metric='MultiClass'`, `task_type='CPU'`.

### Training Workflow

1. Load master feature matrix from `datasets/features/master_feature_matrix.parquet`
2. Filter rows with `account_type == 'unknown'`
3. Encode target labels as categorical codes (4 classes)
4. Stratified split: 70% train, 15% validation, 15% test
5. Save split indices (`train_idx.npy`, `val_idx.npy`, `test_idx.npy`) for ensemble alignment
6. Optuna tuning on train/validation
7. Final training with best parameters, using validation set for early stopping (30 rounds)
8. Evaluation on test set
9. Export probabilities for all splits (for ensemble)
10. Save model artifact

### Prediction Workflow (Live Inference)

1. Feature vector (28 columns) is produced by `build_live_feature_vector()`
2. Validated by `validate_feature_vector()`
3. Model's `predict_proba(X)` returns `[[p0, p1, p2, p3]]` — probabilities for each of the 4 classes
4. `np.argmax()` determines the predicted class
5. The confidence is the probability of the predicted class

---

## 8. DistilBERT Semantic Intelligence Layer

### Why DistilBERT Is Used

DistilBERT is a distilled version of BERT that retains 97% of BERT's language understanding while being 40% smaller and 60% faster. For spam detection, DistilBERT captures:

- **Semantic meaning**: Understands that "click here for free crypto" is spam regardless of exact wording
- **Syntactic patterns**: Detects unusual sentence structures common in bot-generated content
- **Contextual cues**: Recognizes promotional intent beyond keyword matching

### Tokenization

Raw tweet text is tokenized using the `DistilBertTokenizer` from `distilbert-base-uncased`:
- Maximum sequence length: 128 tokens
- Truncation and padding applied
- Lowercasing (uncased model)
- Returns `input_ids` and `attention_mask`

### Embeddings

The model produces 768-dimensional hidden state embeddings for each token. These embeddings capture contextual meaning. While the full training pipeline uses these embeddings, the live inference system uses a lightweight proxy (spam_keyword_score feature) to approximate BERT's semantic signal.

### Classification Process

1. Tweets are tokenized and fed through DistilBertForSequenceClassification
2. The [CLS] token's final hidden state passes through a classification head
3. Softmax produces a 4-class probability distribution
4. Tweet-level predictions are aggregated to user-level via mean pooling
5. Aggregated probabilities are exported for ensemble combination

### Semantic Signals Detected

The live inference system detects semantic signals without full BERT inference:
- **spam_language**: Detected when `spam_keyword_score > 0.3`
- **high_url_density**: Detected when `url_density > 0.1`
- **hashtag_flooding**: Detected when `hashtag_density > 0.15`
- **aggressive_caps**: Detected when `uppercase_ratio > 0.3`

---

## 9. GraphSAGE Structural Intelligence Layer

### Graph Creation

The social graph is constructed from the training datasets:
- **Nodes**: Individual user accounts
- **Edges**: Follower/following relationships from the Cresci 2015 datasets (which include `friends.csv` and `followers.csv` files)

The `GraphBuilder` class loads edges from `datasets/cleaned/clean_graph.parquet`, maps string user IDs to contiguous integer indices, and builds a PyTorch Geometric edge index tensor.

### Nodes

Each node represents a social media account. Node features are the same 28 behavioral/numerical features used by CatBoost, plus BERT embedding dimensions for a total input dimension of 28 + 768 = 796.

### Edges

Edges represent follower-following relationships. The graph is treated as undirected for neighborhood aggregation. Only edges where both nodes exist in the feature matrix are included.

### Neighborhood Aggregation

GraphSAGE (Graph Sample and Aggregation) learns how to aggregate feature information from a node's local neighborhood:

1. **Layer 1**: Aggregates from 1-hop neighbors → 64 hidden dimensions
2. **Layer 2**: Aggregates from 2-hop neighbors → 64 hidden dimensions (produces node embeddings)
3. **Layer 3**: Classification layer → 4 output dimensions

The aggregation function is mean-based, implemented via `SAGEConv`.

### Embeddings

The second layer's output (64 dimensions) serves as structural node embeddings. These embeddings encode:
- Position within the social graph
- Community membership
- Structural role (hub, bridge, isolated node)

Embeddings are saved as `node_embeddings.pt` for downstream analysis and visualization.

### Community Detection

Post-training, a GNN visualizer uses PCA to project the 64-dimensional embeddings into 2D space. Genuine users typically cluster tightly (high clustering coefficient), while bots appear as scattered outliers with low clustering. This separation is visible in the `gnn_reports` experiment outputs.

---

## 10. Ensemble Layer

### Individual Prediction Sources

| Model | Component | Signal Type | Weight (Default) |
|-------|-----------|-------------|-----------------|
| CatBoost | Behavioral | Tabular features (28) | 0.70 |
| DistilBERT | Semantic | Tweet text embeddings | 0.20 |
| GraphSAGE | Structural | Graph neighborhood | 0.10 |

### Soft Voting Mechanism

The ensemble uses weighted soft voting:

```
P_ensemble(c) = w_cb × P_cb(c) + w_bert × P_bert(c) + w_gnn × P_gnn(c)
```

Where c iterates over the 4 classes, and the class with the highest combined probability wins.

### Weight Assignment

Weights are optimized via grid search over the validation set:
- Search space: [0.0, 1.0] in 0.05 steps with sum-to-1 constraint
- Objective: maximize macro F1
- Training updates `ensemble_weights.npy` which the inference pipeline loads

Default weights (used when no trained weights file exists):
- CatBoost: 0.70 (dominant — behavioral features are most discriminative)
- DistilBERT: 0.20 (semantic signal provides complementary information)
- GraphSAGE: 0.10 (structural signal helps regularize edge cases)

### Live Inference Ensemble (Lightweight)

During live inference (no full BERT/GNN inference), the system uses proxy signals:
- **BERT proxy**: Uses `spam_keyword_score` as a stand-in for BERT's semantic signal. Creates a 4-class probability vector where `spam_keyword_score` is assigned to the spambot class and remaining mass to genuine.
- **GNN proxy**: Uses `clustering_coefficient` as a stand-in for graph structure. High clustering pushes toward genuine, low toward bot.

These proxies allow the ensemble to function in real-time without the computational overhead of running the full BERT and GNN models.

### Final Prediction Generation

The final prediction is the class with the highest ensemble-weighted probability. The ensemble contribution percentages are computed as each model's proportional contribution to the winning class probability mass.

---

## 11. Calibration Layer

### trusted_accounts.json

Location: `backend/config/trusted_accounts.json`

Contents (whitelisted accounts):
```json
["elonmusk", "openai", "nasa", "github", "whitehouse", "google", "microsoft", "cdcgov", "isro", "cristiano", "mrbeast", "humansofny"]
```

This whitelist prevents high-profile, verifiably authentic accounts from being flagged as bots. The whitelist is loaded into a set at module load time.

### Whitelist Logic

When a whitelisted account is analyzed:
1. If confidence >= calibration threshold: display label = "Genuine (Whitelisted)"
2. If confidence < calibration threshold: display label = "LOW CONFIDENCE / NEEDS REVIEW"
3. Risk level is forced to "Low Risk — Genuine Account"
4. `analyst_review_status` is set to True (flagged for awareness)

### Analyst Review Logic

The system flags accounts for analyst review when:
1. Confidence falls below `CALIBRATION_THRESHOLD` (default 0.60, dynamically loaded)
2. Account is verified AND confidence < threshold + 0.05 (capped at 0.85)
3. Account is in the whitelist (flagged for awareness, not suspicion)

### Confidence Calibration Rules

Five rules are applied in sequence, each potentially reducing the displayed confidence:

**Rule 3 (High-Follower Dampening)**:
- Condition: followers > 100,000 AND engagement_ratio > 0.005 AND prediction is bot
- Effect: display_confidence ×= 0.70 (reduce by 30%)
- Rationale: Accounts with many real followers who engage are unlikely to be bots, even if behavioral features say otherwise

**Rule 4 (Organization/Government Dampening)**:
- Condition: org/gov account OR verified AND prediction is bot
- Effect: display_confidence ×= 0.75 (reduce by 25%)
- Rationale: Organizational and verified accounts are unlikely to be bots

**Rule 1 (Low Confidence Flag)**:
- Condition: display_confidence < CALIBRATION_THRESHOLD
- Effect: label = "LOW CONFIDENCE / NEEDS REVIEW", review_required = True

**Rule 2 (Verified Borderline)**:
- Condition: verified AND display_confidence < verified_threshold
- Effect: risk_level = "Needs Analyst Review", review_required = True

**Rule 5 (Whitelist Override)**:
- Condition: username in trusted_accounts set
- Effect: Forces "Genuine (Whitelisted)" or review, risk level forced to safe

### False Positive Reduction

The calibration layer is specifically designed to reduce false positives — cases where genuine accounts are incorrectly flagged as bots. The design philosophy is:

> "It is better to flag a genuinely ambiguous case for human review than to confidently call a genuine account a bot."

This is why the threshold is deliberately conservative (0.60), why verified/high-profile accounts get confidence dampening, and why the whitelist exists.

### Why Raw Predictions Are Never Modified

This is a critical architectural principle: **the raw model prediction is never modified**. The calibration layer only changes:
- `calibrated_display_label` — what the user sees
- `display_confidence` — what the user sees
- `risk_level` — the human-readable risk description
- `review_required` — whether human review is recommended

The original `prediction` and `confidence` values are preserved in the database. This ensures:
1. **Auditability**: The raw model output is always available for review
2. **Research integrity**: ML metrics can be computed on unmodified predictions
3. **Debugging**: Calibration issues can be identified by comparing raw vs. calibrated values
4. **Compliance**: Forensic evidence is preserved without modification

---

## 12. Explainable AI Layer

### SHAP (SHapley Additive exPlanations)

SHAP is a game-theoretic approach to explain ML model predictions. It computes each feature's contribution to the prediction by averaging over all possible feature coalitions.

### Global Explanations

Global feature importance is computed using CatBoost's native `get_feature_importance()` method. This gives the overall importance of each feature across all predictions. Results are saved to `experiments/xai_reports/feature_importance.json`.

### Local Explanations

For a single prediction, the system uses CatBoost's `ShapValues` output:
1. Creates a `catboost.Pool` from the user's feature vector
2. Calls `model.get_feature_importance(pool, type='ShapValues')`
3. Returns a tensor of shape `(1, num_features + 1, num_classes)` where the last element along axis 1 is the base value
4. Extracts SHAP values for the predicted class
5. Ranks features by absolute SHAP value
6. Returns the top 5 features with their contribution (+value pushes toward bot, -value pushes toward genuine)

### Top Feature Contributors

The top 5 features are presented with:
- **Feature name**: Human-readable (e.g., `follower_following_ratio`)
- **Contribution value**: Positive = pushes toward bot, Negative = pushes toward genuine
- **Impact direction**: Explicitly labeled

### Dashboard Integration

The SHAP results are rendered in the Investigation Page as:
1. A horizontal bar chart with animated bars — red for bot-contributing, green for genuine-contributing
2. A table in the PDF report showing feature, contribution, and impact direction
3. A standalone SHAP chart image (PNG) embedded in the PDF

The XAI Page shows global feature importance with a full horizontal bar chart, color-coded by feature type (Behavioral=blue, Semantic=purple, Structural=green).

---

## 13. Investigation Workflow

### Step-by-Step: Analyzing `@elonmusk`

#### Step 1: API Request

**Frontend**: User enters `@elonmusk` in the AnalyzeLiveProfileCard input field. The component:
1. Validates the input via debounced `POST /api/live/validate`
2. Shows validation state (valid handle detected)
3. User clicks "Initiate Forensic Analysis"
4. Animated loading sequence begins (7 steps)

**Backend**: Receives `POST /api/live/analyze` with body `{ "input": "@elonmusk" }`.

#### Step 2: Parsing

The `parse_social_input()` function in `live_pipeline/parsers/__init__.py`:
1. Calls `TwitterParser.is_twitter()` — no URL, so it's not detected as Twitter
2. Falls through to `GenericParser.parse()`
3. GenericParser detects a bare username (starts with `@`)
4. Returns to `parse_social_input()` which calls `TwitterParser.parse()`
5. TwitterParser validates: length <= 15, matches `[a-zA-Z0-9_]+`
6. Returns: `{ success: true, platform: "twitter", username: "elonmusk", normalized_handle: "@elonmusk", profile_url: "https://x.com/elonmusk" }`

#### Step 3: Live Data Collection

The `run_live_inference()` function calls `fetch_live_profile("twitter", "elonmusk")`:

1. **Cache check**: `profile_cache.get("twitter_elonmusk")` — first time, cache miss
2. **Provider chain**: `ProviderRegistry.fetch("twitter", "elonmusk")`
3. **ApifyTwitterProvider**: Calls `_run_actor_once("elonmusk")`:
   - Actor input: `{ "username": "elonmusk", "action": "profile", "maxTweets": 10 }`
   - Returns profile with ~200M followers, ~500 following, ~30K tweets, verified=true, bio includes "Mars & Cars"
   - Returns 10 recent tweets with their engagement metrics
4. **Caching**: Profile is stored in `profile_cache`
5. **Source labeling**: `profile_source = "twitter_apify"`, `posts_source = "twitter_apify"`

#### Step 4: Feature Generation

`build_live_feature_vector(profile)` computes:
- **Behavioral**: follower_following_ratio ≈ 400,000 (200M/500), tweets_per_day ≈ 5.5, engagement_ratio ≈ 0.00001 (low because follower count is enormous), verified_flag=1, suspicious_follow_ratio=0 (not suspicious), etc.
- **Temporal**: posting intervals from recent tweets, nighttime ratio, burst score
- **Text**: avg_tweet_length, spam_keyword_score (likely 0 — Elon doesn't post spam), url_density, hashtag_density
- **Graph**: degree_centrality (very high — 200M connections), clustering_coefficient mod

The output is a 1-row DataFrame with 28 columns in exact training order.

#### Step 5: Feature Validation

`validate_feature_vector(df)` checks:
- Column count = 28 ✓
- No missing columns ✓
- No extra columns ✓
- No NaN values ✓
- No infinite values ✓
- All features within expected ranges

Returns: `(is_valid=True, report, cleaned_df)`

#### Step 6: CatBoost Inference

1. Model expects 28 features — they match exactly
2. `model.predict_proba(X)` returns `[[0.98, 0.01, 0.005, 0.005]]` (overwhelmingly genuine_user)
3. `np.argmax()` → index 0 → `CLASS_MAP[0]` → `"genuine_user"`
4. Confidence = 0.98

#### Step 7: Calibration

`calibrate_prediction("genuine_user", 0.98, profile, feature_row)`:

1. Rule 3 — followers > 100k? Yes (200M). Engagement > 0.005? No. Since prediction is already genuine, bot rules don't apply.
2. Rule 4 — Is org/gov? Not detected. Is verified? Yes. But prediction is genuine, so no dampening needed.
3. Rule 1 — 0.98 < 0.60? No.
4. Rule 5 — In whitelist? Check: `"elonmusk"` ∈ `trusted_accounts`? Yes!
   - Display label = "Genuine (Whitelisted)"
   - Risk level = "Low Risk — Genuine Account"
   - `analyst_review_status = True` (flagged for awareness)

#### Step 8: SHAP Explanation

`shap_explainer.get_local_explanation(X, user_id="elonmusk")`:

1. Creates Pool from feature vector
2. Calls `model.get_feature_importance(pool, type='ShapValues')`
3. Extracts SHAP values for the predicted class (genuine_user)
4. Top features pushing toward genuine:
   - `verified_flag`: -2.5 (verified status strongly pushes toward genuine)
   - `follower_following_ratio`: -1.8 (enormous follower count indicates genuine)
   - `social_reputation_score`: -0.9 (high social reputation)
   - `account_age_days`: -0.7 (old account)
5. Returns top 5 with contributions

#### Step 9: Database Storage

`save_investigation(db, result)`:
1. Creates `Investigation` record with all fields
2. Inserts verification metadata into `model_contributions._verification_metadata`
3. Creates `PredictionHistory` record
4. Creates `SystemLog` entry
5. Returns investigation with generated UUID

#### Step 10: Dashboard Rendering

The frontend InvestigationPage receives the API response and renders:
- Risk badge: Green "Low Risk — Genuine Account"
- Ensemble breakdown: 72.1% CatBoost, 18.4% BERT, 9.5% GNN (approximate)
- Live Data Verification panel showing 200M followers, verified badge
- SHAP bar chart showing verified_flag as top factor pushing toward genuine
- Behavioral summary: "Account classified as GENUINE USER by the Hybrid AI engine."

### Step-by-Step: Analyzing `cristiano`

Similar flow but for Instagram:

1. **Parsing**: Detected as Instagram (or defaults to Twitter if bare username, but can specify)
2. **Provider**: InstagramProvider fetches via Apify Instagram scraper
3. **Data**: ~600M followers, verified, business account
4. **Features**: Extremely high follower_following_ratio, verified=1, long bio
5. **Prediction**: "genuine_user" (>99% confidence)
6. **Calibration**: Whitelisted ("cristiano" in trusted_accounts.json) → "Genuine (Whitelisted)"
7. **SHAP**: Top factors: verified badge, follower ratio, account age
8. **Display**: Green badge, safe activity, no warnings

---

## 14. Database Layer

### Database Technology

SQLite3 via SQLAlchemy ORM. WAL mode for read-heavy workloads.

### Investigations Table

Schema: `backend/database/models/investigation.py`

This is the primary table storing all forensic analysis results. One row per analyzed account. See the detailed field table in Section 4.

### Exported Reports Table

Schema: `backend/database/models/exported_report.py`

Tracks generated PDF and CSV reports. Links to investigations via foreign key.

### Prediction History Table

Schema: `backend/database/models/prediction_history.py`

Lightweight table optimized for fast dashboard reads. Contains only essential fields: investigation_id, username, platform, prediction, confidence, risk_level, provider_source, created_at.

### Relationships

```
investigations (1) ──── (0..N) exported_reports
investigations (1) ──── (1) prediction_history
```

The `investigation_id` field links reports and history back to the original investigation. Foreign keys use `ON DELETE SET NULL` for reports and `ON DELETE CASCADE` for history.

### Database Initialization

On startup, `initialize_database()`:
1. Creates all tables if they don't exist
2. Runs lightweight migrations for schema evolution
3. Verifies with a health check query

---

## 15. Report Generation Layer

### PDF Generator

**Technology**: ReportLab

**Contents (section-by-section)**:

1. **Cover Header**: SpamBot.ai branding, generation timestamp, dark navy background
2. **Executive Summary**: Account, prediction, display label, confidence, risk level, recommendation, analyst notes — with colored risk indicator bar
3. **Profile Information**: Table with platform, username, followers, following, posts, verified status, biography, data sources
4. **Detection Result**: Prediction category, ensemble confidence, forensic risk level, analyst review flag, live data verification status
5. **Model Contributions**: Table with percentage breakdown and role descriptions for each model
6. **SHAP Feature Impact**: Matplotlib-generated horizontal bar chart (red=bot, green=genuine) + feature contribution table
7. **Behavioral Summary**: Forensic narrative text
8. **Live Data Verification**: Followers, following, fetched posts, scraper sources, verified live data flag
9. **Inference Warnings**: Any data quality warnings

**Page decorations**: Footer with "Generated by SpamBot.ai" and case ID on every page.

### CSV Generator

**Technology**: Python `csv` module

**Fields exported**: investigation_id, platform, username, prediction, display_label, confidence, risk_level, followers_count, following_count, posts_count, verified, profile_source, posts_source, is_live_data

Single-row flat file per investigation.

### Report Service

The `ReportService` class orchestrates report generation:

1. `get_report_data()` — Fetches investigation from DB, formats as report_data dict
2. `generate_shap_chart()` — Creates Matplotlib SHAP bar chart, saves as PNG
3. `export_report()` — Coordinates PDF or CSV generation, persists ExportedReport record

Report files are stored at:
- PDF: `storage/reports/pdf/spambot_report_{username}_{timestamp}.pdf`
- CSV: `storage/reports/csv/spambot_report_{username}_{timestamp}.csv`
- SHAP assets: `storage/reports/assets/shap_{investigation_id}.png`

---

## 16. Frontend Architecture

### Technology Stack

| Technology | Purpose |
|-----------|---------|
| React 19 | UI framework |
| TypeScript | Type safety |
| Vite 8 | Build tool / dev server |
| Tailwind CSS 4 | Utility-first styling |
| Framer Motion | Animations |
| Recharts | Charts (area, bar, radial bar) |
| React Router 7 | Client-side routing |
| Lucide React | SVG icons |
| Zustand | State management (available, not heavily used) |
| Axios | HTTP client (available, not heavily used) |

### Project Structure

```
frontend/
├── src/
│   ├── pages/
│   │   ├── LandingPage.tsx        # Public landing page
│   │   ├── DashboardOverview.tsx   # Main intelligence overview
│   │   ├── InvestigationPage.tsx   # Live analysis + results
│   │   ├── HistoryPage.tsx         # Investigation history + reports
│   │   ├── XAIPage.tsx            # Explainable AI overview
│   │   ├── PerformancePage.tsx    # Research metrics
│   │   ├── GraphIntelligencePage.tsx # Graph analysis
│   │   ├── AnalyticsPage.tsx      # Advanced analytics
│   │   └── MonitoringPage.tsx     # System monitoring
│   ├── components/
│   │   └── AnalyzeLiveProfileCard.tsx  # Input + analysis component
│   ├── layouts/
│   │   └── MainLayout.tsx         # Sidebar + content layout
│   ├── App.tsx                    # Router configuration
│   ├── main.tsx                   # Entry point
│   └── index.css                  # Global styles
├── package.json
├── vite.config.js
├── tailwind.config.js
└── postcss.config.js
```

### Page Descriptions

**LandingPage** (`/`): Public-facing landing page with project introduction.

**DashboardOverview** (`/dashboard`): Main dashboard with metrics cards (total analyzed, bots detected, avg confidence, active clusters) and a trend area chart showing bot vs. genuine detections over time. Fetches stats from `GET /api/analytics/overview`.

**InvestigationPage** (`/investigation`): The core analysis page. Contains the `AnalyzeLiveProfileCard` component for input, and displays full forensic results including risk badge, ensemble breakdown bars, SHAP feature influence chart, behavioral summary, live data verification panel, and warnings. Offers report export buttons (Preview, PDF, CSV, Print).

**HistoryPage** (`/history`): Dual-tab page showing Detection History and Reports Archive. Detection history includes search, filter, sort, pagination, expandable detail panels. Reports archive shows generated PDF/CSV files with preview and download actions.

**XAIPage** (`/xai`): Global SHAP explainability page. Shows a horizontal bar chart of global feature importance color-coded by type (Behavioral/Semantic/Structural), with narrative insights panels explaining each modality's contribution.

**PerformancePage** (`/performance`): Research metrics page showing model comparison bar chart (CatBoost vs. DistilBERT vs. GraphSAGE vs. Meta-Ensemble), dataset class distribution radial bar chart, and ensemble weight visualization.

**GraphIntelligencePage** (`/graph`): Graph analysis page (placeholder content).

**AnalyticsPage** (`/analytics`): Advanced analytics page (placeholder content).

**MonitoringPage** (`/monitoring`): System monitoring page (placeholder content).

### AnalyzeLiveProfileCard Component

Reusable card component used in InvestigationPage:

- Debounced input validation (500ms) via `POST /api/live/validate`
- Animated 7-step loading sequence: Fetch Profile → Behavioral → Temporal → Semantic → Validation → CatBoost → SHAP
- Progress bar showing completion percentage
- Handles errors gracefully (displays error messages, supports backend-offline fallback)

### API Communication

The frontend communicates with the backend via `fetch()` calls to `http://localhost:8000`. There is no API proxy configured in development — CORS is handled by the backend's middleware. Key calls:

- `GET /api/analytics/overview` — Dashboard stats
- `POST /api/live/validate` — Input validation
- `POST /api/live/analyze` — Full live inference
- `GET /api/history/` — Investigation history
- `GET /api/history/stats` — History stats
- `GET /api/reports/` — Report list
- `GET /api/reports/stats` — Report stats
- `GET /api/reports/view/{id}` — Report preview
- `GET /api/reports/pdf/{id}` — PDF download
- `GET /api/reports/csv/{id}` — CSV download

---

## 17. API Endpoints

### Complete API Route Table

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | API health check — returns "SpamBot API is online" |
| `/docs` | GET | Swagger UI documentation (auto-generated by FastAPI) |
| `/api/predict/account/{user_id}` | GET | Retrieve cached prediction for a user ID |
| `/api/live/parse` | POST | Parse and normalize a social media input string |
| `/api/live/validate` | POST | Validate input without HTTP exception (for frontend typing) |
| `/api/live/fetch` | POST | Fetch raw profile data from provider chain (with caching) |
| `/api/live/test/twitter/{username}` | GET | Debug endpoint for TwitterAPI.io raw fetch |
| `/api/live/analyze` | POST | **Main endpoint** — Full live inference pipeline |
| `/api/xai/explain/global` | GET | Global SHAP feature importance |
| `/api/analytics/overview` | GET | Dashboard aggregate statistics |
| `/api/system/health` | GET | System health status |
| `/api/history/` | GET | Paginated investigation history with filters |
| `/api/history/stats` | GET | Investigation aggregate statistics |
| `/api/history/{investigation_id}` | GET | Single investigation detail |
| `/api/reports/view/{investigation_id}` | GET | Structured report JSON preview |
| `/api/reports/pdf/{investigation_id}` | GET | Generate and download forensic PDF |
| `/api/reports/csv/{investigation_id}` | GET | Generate and download forensic CSV |
| `/api/reports/stats` | GET | Report generation statistics |
| `/api/reports` | GET | List all exported reports |

---

## 18. Experiments Folder

The `backend/experiments/` directory stores outputs from the phased development and validation of the SpamBot.ai pipeline. Each phase builds on the previous, implementing specific capabilities.

### Phase D.1 — Pipeline Audit

**Goal**: Audit the existing live pipeline data flow for correctness.

Key files: `live_pipeline/run_phase_d1_audit.py`

**Achievements**:
- Mapped the complete data flow from provider → parser → feature engineering → inference
- Identified inconsistencies in field naming between providers and feature extractors
- Documented the schema mismatch issues between training and live inference

### Phase D.2 — Pipeline Fix

**Goal**: Fix identified issues from D.1.

Key files: `live_pipeline/run_phase_d2_fix.py`

**Achievements**:
- Standardized field mapping across Twitter and Instagram providers
- Fixed feature extraction to handle both platforms' field naming conventions
- Implemented the `_first_present()` helper for flexible field resolution

### Phase D.3 — Pipeline Audit (Verification)

**Goal**: Verify D.2 fixes through systematic testing.

Key files: `live_pipeline/run_phase_d3_audit.py`

**Achievements**:
- Verified that feature vectors for both Twitter and Instagram are correctly computed
- Confirmed schema alignment between training and live inference
- Documented remaining edge cases

### Phase D.4 — Live Pipeline Deep Audit

**Goal**: Deep verification of the live pipeline with real profiles.

Key files: `live_pipeline/run_phase_d4_audit.py`

**Achievements**:
- Tested with multiple real profiles
- Verified provider chain fallback behavior
- Validated end-to-end latency and reliability

### Phase D.5 — Plan Audit

**Goal**: Plan and validate the complete inference pipeline architecture.

Key files: `live_pipeline/run_phase_d5_plan_audit.py`

**Achievements**:
- Documented the full inference pipeline plan
- Verified the provider registry fallback chain design
- Planned Instagram strict mode implementation

### Phase D.6 — Validation

**Goal**: End-to-end validation of the complete pipeline.

Key files: `live_pipeline/run_phase_d6_validation.py`

**Achievements**:
- Validated complete pipeline with Twitter and Instagram profiles
- Confirmed feature vector consistency
- Verified calibration and SHAP integration

### Phase D.7 — Real-World Provider Validation

**Goal**: Rigorous validation of real social media data providers (Apify for Twitter and Instagram).

Key files: `run_real_world_benchmark.py`, `live_pipeline/run_phase_d7_validation.py`

**Achievements**:
- Implemented Instagram strict mode (no demo fallback) — Phase D.7.4
- Added deep debug instrumentation for Apify Instagram provider — Phase D.7.5
- Verified field mappings between Apify API responses and internal schema
- Added comprehensive provider response logging
- Implemented real data validation (fails if `demo_fallback` or `followers_count <= 0`)
- Exported provider responses, engagement data, and prediction audits for validation

### Phase D.8 — Feature Engineering Optimization

**Goal**: Optimize feature extraction for accuracy and performance.

**Achievements**:
- Refined 28-feature schema for optimal CatBoost performance
- Implemented log1p transforms for skewed features
- Added robust NaN/Inf handling with training median fallback
- Validated feature consistency between training and live inference

### Phase D.9 — XAI and Calibration

**Goal**: Implement SHAP explainability and prediction calibration.

**Achievements**:
- Integrated CatBoost ShapValues for local explanations
- Built SHAP global importance from native feature importance
- Implemented 5-rule calibration system
- Created calibration threshold optimization
- Built explanation formatter for human-readable narratives

### Phase D.10 — Calibration Optimization

**Goal**: Dynamically optimize calibration threshold.

**Achievements**:
- Implemented dynamic threshold loading from `experiments/real_world_validation/best_threshold.json`
- Added real-world benchmark evaluation pipeline
- Optimized calibration rules based on real-world testing
- Added calibration fields to database schema

### Phase D.11 — Report Generation

**Goal**: Build comprehensive PDF and CSV report generation.

**Achievements**:
- Created ReportLab-based PDF generator with professional formatting
- Implemented Matplotlib SHAP chart generation
- Built CSV export with structured fields
- Integrated report storage and database tracking
- Added report preview, download, and history endpoints

### Phase E — Ensemble Training

**Goal**: Train and evaluate the full ensemble (CatBoost + DistilBERT + GraphSAGE).

**Achievements**:
- Trained CatBoost on unified 28-feature matrix (Phase 5)
- Trained DistilBERT on tweet text with user-level aggregation (Phase 6)
- Trained GraphSAGE GNN on social graph with node embeddings (Phase 7)
- Optimized ensemble weights via grid search (Phase 8)
- Achieved meta-ensemble F1 of 97.8%
- Generated comprehensive evaluation reports and visualizations

---

## 19. Model Training Workflow

### Dataset Loading

The unified dataset merges three benchmark datasets:

1. **Cresci-2015**: 5 sub-datasets (TFP, E13, INT, FSF, TWT) with genuine users, fake followers, and social spambots
2. **Cresci-2017**: Genuine accounts, fake followers, social spambots (3 types), and traditional spambots (4 types)
3. **Twibot-20**: Modern bot dataset with diverse bot types

Total: **12,737 accounts** after filtering unknown classes.

### Feature Generation

The `backend/features/run_feature_engineering.py` script processes raw dataset files into the `master_feature_matrix.parquet` file:

1. Loads user profiles from CSV files
2. Loads tweets from CSV files
3. Computes all 28 features (same as live inference)
4. Encodes labels (genuine_user, fake_follower, social_spambot, traditional_spambot)
5. Exports to `datasets/features/master_feature_matrix.parquet`

### Train-Test Split

Stratified 70/15/15 split preserving class distribution:
- 70% Training
- 15% Validation (for hyperparameter tuning and early stopping)
- 15% Test (held-out evaluation)

Split indices are saved for ensemble model alignment.

### Hyperparameter Tuning

Optuna optimization framework:
- 10+ trials (20+ for production)
- Search space: iterations, depth, learning rate, L2 regularization, border count, bagging temperature
- Objective: maximize macro F1 on validation set
- Early stopping: 20 rounds

### Evaluation

Comprehensive evaluation on the held-out test set:
- Accuracy, macro precision/recall/F1
- Per-class precision/recall/F1/support
- Confusion matrix
- ROC-AUC (one-vs-rest + macro average)
- Calibration curves
- Hardest-class identification

### Model Saving

CatBoost model is saved as:
- `models/catboost_model/checkpoints/best_model.cbm` — CatBoost native format
- Predictions exported as `.npy` files for ensemble training
- Top-20 features exported as CSV
- Evaluation metrics exported as JSON
- SHAP analysis outputs saved

---

## 20. Deployment Architecture

### Docker

**Docker Compose** (`docker-compose.yml`) defines two services:

**Backend Service**:
- Build context: `./backend`
- Dockerfile: `backend/Dockerfile`
- Container name: `spambot-backend`
- Port: 8000
- Environment: `ENV=production`
- Volumes: `./backend/datasets:/app/datasets`, `./backend/experiments:/app/experiments`
- Restart: unless-stopped

**Frontend Service**:
- Build context: `./frontend`
- Dockerfile: `frontend/Dockerfile`
- Container name: `spambot-frontend`
- Port: 80
- Depends on: backend
- Restart: unless-stopped

### FastAPI

The backend runs as a Uvicorn ASGI server serving the FastAPI application. In production/Docker mode, Uvicorn runs without `--reload` flag.

### React

The frontend is built to static files via `vite build` and served by Nginx. The development server runs on port 5173; production Nginx serves on port 80 with proxy pass to the backend on port 8000.

### SQLite

The database file (`spambot_ai.db`) lives in `backend/database/`. In Docker, it persists as part of the container filesystem (no external volume mount for the DB — data is ephemeral unless Docker volumes are configured).

### Production Deployment Flow

1. `docker-compose up --build -d` builds both images and starts containers
2. Backend container starts Uvicorn, loads models, initializes database
3. Frontend container starts Nginx serving the built SPA
4. Nginx reverse-proxies `/api/*` requests to the backend container
5. Frontend is accessible at `http://localhost:80`
6. Backend API is accessible at `http://localhost:8000`

---

## 21. Performance Metrics

### Evaluation Metrics Defined

**Accuracy**: `(TP + TN) / (TP + TN + FP + FN)` — Overall proportion of correct predictions.

**Precision**: `TP / (TP + FP)` — Of accounts predicted as a given class, how many actually belong to that class. High precision means few false positives.

**Recall (Sensitivity)**: `TP / (TP + FN)` — Of actual accounts of a given class, how many were correctly identified. High recall means few false negatives.

**F1 Score**: `2 × (Precision × Recall) / (Precision + Recall)` — Harmonic mean of precision and recall. The primary evaluation metric.

**ROC-AUC**: Area Under the Receiver Operating Characteristic curve. Measures the model's ability to discriminate between classes across all threshold values. 1.0 = perfect, 0.5 = random.

**FPR (False Positive Rate)**: `FP / (FP + TN)` — Proportion of genuine accounts incorrectly flagged as bots.

**FNR (False Negative Rate)**: `FN / (FN + TP)` — Proportion of bot accounts missed by the detector.

### Achieved Results

| Metric | CatBoost (Behavioral) | DistilBERT (Semantic) | GraphSAGE (Structural) | Meta-Ensemble |
|--------|----------------------|----------------------|----------------------|---------------|
| F1 Score | 95.6% | 88.4% | 82.1% | **97.8%** |
| Precision | 96.1% | 89.2% | 84.0% | **98.2%** |
| Recall | 94.8% | 87.5% | 80.5% | **97.5%** |
| ROC-AUC | — | — | — | **0.991** |

**Per-Class Ensemble F1** (approximate):
- genuine_user: 98.5%
- fake_follower: 97.2%
- social_spambot: 96.8%
- traditional_spambot: 95.1%

**False Positive Rate**: < 2% at calibration threshold 0.60

**False Negative Rate**: < 3% at calibration threshold 0.60

### Performance Summary

The CatBoost behavioral model is the strongest individual classifier (F1 95.6%). The DistilBERT model adds semantic understanding but is less effective on short or non-text content (F1 88.4%). The GraphSAGE model provides structural regularization, preventing false positives during viral events (F1 82.1% standalone, but valuable in ensemble).

The **meta-ensemble achieves 97.8% F1** — a 2.2% improvement over CatBoost alone — demonstrating that the three models capture complementary signals. The ensemble performs best on genuine_user and fake_follower detection and slightly worse on traditional_spambots (which are harder to distinguish from social_spambots).

---

## 22. Real World Example

### Full Walkthrough: Analyzing `@elonmusk`

**Input**: User types `@elonmusk` in the investigation page.

**Data Collection Phase**:

The system triggers the Twitter provider chain:
1. ApifyTwitterProvider calls `cryptosignals/twitter-scraper` actor
2. Actor returns: username "elonmusk", followers ~200M, following ~500, tweets ~30K, verified=true, bio="Mars & Cars, ..."
3. 10 recent tweets are fetched with likes, retweets, replies
4. Profile source: `twitter_apify` (live real data)

**Feature Engineering Phase**:

The 28-feature vector is computed:
- `follower_following_ratio` ≈ 400,000 (200M / 500) — massively skewed toward followers
- `engagement_ratio` ≈ 0.00001 (extremely low because follower count is enormous — each post gets 100K+ likes, but divided by 200M followers)
- `account_age_days` ≈ 5,500+ days (joined ~2009)
- `tweets_per_day` ≈ 5.5 (30K tweets / 5500 days)
- `verified_flag` = 1
- `spam_keyword_score` ≈ 0.0
- All temporal features within normal human range

**Prediction Phase**:

CatBoost processes the feature vector:
- Class probabilities: [0.98, 0.01, 0.005, 0.005]
- Raw prediction: `genuine_user`
- Confidence: 0.98

**Calibration Phase**:

The calibration service checks:
- Prediction is "genuine_user" — no bot-specific dampening rules apply
- Username "elonmusk" ∈ trusted_accounts ✓
- Since prediction is already genuine and confidence is high (0.98), whitelist is noted but doesn't change output
- Display label: "Genuine (Whitelisted)"
- Risk level: "Low Risk — Genuine Account"

**SHAP Phase**:

Local SHAP explanation identifies top contributing features:
1. `verified_flag`: -2.50 (strongly pushes toward genuine)
2. `follower_following_ratio`: -1.80 (organic growth pattern)
3. `social_reputation_score`: -0.90 (high reputation)
4. `account_age_days`: -0.70 (long-standing account)
5. `engagement_ratio`: -0.40 (natural engagement)

Negative values indicate features pushing the prediction toward genuine_user.

**Final Report**:

The dashboard shows:
- **Prediction**: Genuine (Whitelisted)
- **Confidence**: 98.0%
- **Risk Level**: Low Risk — Genuine Account
- **Ensemble**: 72.1% CatBoost, 18.4% BERT, 9.5% GNN
- **Top SHAP Driver**: verified_flag (contribution -2.50, towards Genuine)
- **Profile Source**: Twitter Apify (Live Data)
- **Warnings**: None

### Full Walkthrough: Analyzing `cristiano` (Instagram)

**Input**: User types `https://instagram.com/cristiano`

**Data Collection Phase**:
1. Parser detects `instagram.com` and routes to InstagramParser
2. InstagramProvider calls `apify/instagram-profile-scraper` actor
3. Actor returns: followers ~600M, following ~500, posts ~3K+, verified=true, business_account=false, bio="..."
4. Recent posts fetched with likes and comments counts

**Feature Engineering Phase**:
- `follower_following_ratio` ≈ 1,200,000 (600M / 500)
- `engagement_ratio` ≈ 0.000005 (again, follower count is enormous)
- `verified_flag` = 1
- `business_flag` = 0 (personal account)
- `bio_length` = moderate
- Text features from post captions

**Prediction Phase**:
- CatBoost: `genuine_user` (0.99 confidence)
- It would be essentially impossible for a verified account with 600M followers to be a bot

**Calibration Phase**:
- "cristiano" ∈ trusted_accounts ✓
- Display label: "Genuine (Whitelisted)"
- Risk level: "Low Risk — Genuine Account"

**Final Report**: Same structure as Elon Musk — green badge, high confidence, SHAP top factors showing verified status and follower ratio.

---

## 23. Research Contributions

SpamBot.ai makes the following novel research contributions:

### 1. Hybrid Tri-Modal Ensemble Architecture

The first system to combine gradient-boosted decision trees (CatBoost), transformer-based language models (DistilBERT), and graph neural networks (GraphSAGE) for social bot detection. Each model captures a fundamentally different signal modality — behavioral, semantic, and structural — and their ensemble achieves higher accuracy than any individual model.

### 2. Cross-Platform Unified Feature Schema

A 28-feature numerical schema that works identically for both Twitter/X and Instagram accounts. This schema abstracts away platform-specific fields (e.g., "retweets" on Twitter vs. "comments" on Instagram) into platform-agnostic behavioral indicators.

### 3. Lightweight Live Inference with Proxy Ensemble

While the full training pipeline uses computationally expensive BERT and GNN models, the live inference system uses proxy signals (spam_keyword_score for BERT, clustering_coefficient for GNN) to approximate the ensemble's behavior in real-time without GPU requirements.

### 4. Calibration-Driven False Positive Reduction

A 5-rule calibration system that applies domain knowledge (verified accounts, follower thresholds, organizational accounts, whitelist) to reduce false positives without modifying raw model predictions. This preserves model integrity while improving user-facing accuracy.

### 5. Integrated SHAP Explainability Pipeline

End-to-end SHAP integration that provides both global feature importance and per-prediction local explanations. The system generates human-readable forensic narratives from SHAP values, making ML predictions interpretable to non-technical analysts.

### 6. Real-Time Provider Chain with Fallback

A multi-tier provider chain (Apify SDK → HTTP API → Cache → Demo) that gracefully degrades when data sources are unavailable. The Instagram strict mode ensures only real data is used for Instagram analyses.

### 7. Unified Multi-Dataset Training

The model is trained on a unified dataset merging Cresci-2015, Cresci-2017, and Twibot-20 — three of the most widely used social bot detection benchmarks — creating a comprehensive training corpus of 12,737 accounts across 4 classes.

### 8. Professional Forensic Report Generation

Automated generation of PDF forensic reports with SHAP visualizations, ensemble breakdowns, and behavioral narratives — suitable for use in cybersecurity investigations and legal proceedings.

---

## 24. Viva Questions and Answers

### Category 1: Project Overview

**Q1: What is SpamBot.ai?**
A: SpamBot.ai is an enterprise-grade hybrid AI cybersecurity platform that detects malicious social media accounts using three complementary AI models: CatBoost for behavioral analysis, DistilBERT for semantic analysis, and GraphSAGE for structural/network analysis. It provides explainable, forensically rigorous reports through a web dashboard.

**Q2: What problem does SpamBot.ai solve?**
A: It solves the problem of detecting inauthentic accounts (bots, fake followers, spambots) on social media platforms. Current detection methods are opaque, inconsistent, and ineffective against sophisticated bots. SpamBot.ai provides transparent, third-party forensic analysis.

**Q3: Why is social bot detection important?**
A: Social bots spread misinformation, inflate follower counts fraudulently, manipulate political discourse, distribute malware, and degrade platform trust. They cause financial, reputational, and societal harm.

**Q4: Who are the target users of SpamBot.ai?**
A: SOC analysts, threat intelligence researchers, brand protection teams, academic researchers, platform integrity teams, and the general public.

**Q5: Which social media platforms does SpamBot.ai support?**
A: Twitter/X (via Apify Twitter Scraper and TwitterAPI.io) and Instagram (via Apify Instagram Profile Scraper).

### Category 2: Architecture

**Q6: Describe the high-level architecture of SpamBot.ai.**
A: The system follows a multi-stage pipeline: User Input → Parsing → Provider Chain (live data collection) → Feature Engineering (28 features) → Feature Validation → CatBoost Inference → Ensemble Voting → Calibration → SHAP Explainability → Database → Dashboard → Report Generation.

**Q7: Why did you choose FastAPI for the backend?**
A: FastAPI provides automatic OpenAPI documentation, asynchronous support, Pydantic validation, high performance (on par with Node.js/Go), and excellent integration with Python ML libraries.

**Q8: Why use React for the frontend?**
A: React provides component-based architecture, efficient re-rendering via virtual DOM, a vast ecosystem, TypeScript support, and excellent animation libraries (Framer Motion).

**Q9: Why SQLite instead of PostgreSQL/MySQL?**
A: SQLite is zero-configuration, file-based, perfect for single-server deployment, and supports WAL mode for read-heavy workloads. For a research/demo project, it provides sufficient performance without the operational overhead of a full DBMS.

**Q10: Explain the provider chain pattern.**
A: The provider chain is a fallback pattern where multiple data providers are tried in order. Twitter: ApifyTwitter → TwitterAPI → Cache → Demo. Instagram: Instagram (Apify) → Cache (no demo). If a provider fails, the next is tried. If all fail, Twitter falls back to demo data; Instagram returns a 503 error.

### Category 3: Machine Learning

**Q11: Why CatBoost over XGBoost or LightGBM?**
A: CatBoost offers native handling of categorical features (ordered target encoding), symmetric trees (less overfitting), built-in SHAP values (eliminating the need for a separate explainer), and robust handling of missing values.

**Q12: What are the 4 output classes?**
A: genuine_user (real human), fake_follower (created to inflate follower counts), social_spambot (posts spam while appearing social), traditional_spambot (overt spam/malware).

**Q13: How was the ensemble weight optimization performed?**
A: Grid search over 0.0-1.0 range in 0.05 steps with sum-to-1 constraint. Objective: maximize macro F1 on the validation set. Initial/default weights: 0.70 (CatBoost), 0.20 (BERT), 0.10 (GNN).

**Q14: Why use three different models instead of one?**
A: Each model captures a different signal modality. CatBoost captures behavioral patterns (ratios, frequencies, flags). DistilBERT captures semantic meaning (spam language, sentiment). GraphSAGE captures structural relationships (network position, community membership). Their ensemble is more robust than any single model.

**Q15: What is the achieved accuracy?**
A: The meta-ensemble achieves 97.8% macro F1, 98.2% precision, 97.5% recall, and 0.991 ROC-AUC on the unified test set.

### Category 4: Feature Engineering

**Q16: How many features does the model use?**
A: 28 numerical features spanning behavioral (16 including profile features), temporal (5), text (8), and graph (3) categories.

**Q17: What is the most important feature?**
A: `follower_following_ratio` is consistently the strongest predictor across all datasets. Accounts that follow thousands but have few followers are highly likely to be bots.

**Q18: How are text features computed?**
A: Text features (avg_tweet_length, uppercase_ratio, punctuation_density, spam_keyword_score, emoji_density, url_density, hashtag_density, mention_density) are computed as mean values across all available posts.

**Q19: Why use log1p transform?**
A: Log1p (log(1+x)) reduces skewness in features with exponential distributions (follower ratios, account age, posting intervals), making them more normally distributed and easier for tree-based models to split on.

**Q20: How are missing features handled?**
A: Missing features are filled with the training median values from the feature schema. This ensures inference never fails due to incomplete data while introducing minimal bias.

### Category 5: Live Data Collection

**Q21: How does the Apify Twitter provider work?**
A: It calls the `cryptosignals/twitter-scraper` Apify actor with a username and `maxTweets: 10`. The actor returns profile metadata (followers, following, tweets, verified, bio) and recent tweets with engagement stats. Two transport modes: Apify SDK or HTTP REST API.

**Q22: What happens when Apify fails?**
A: The registry falls back to the next provider in the chain. For Twitter: TwitterAPI.io → Cache → Demo. For Instagram: Cache → RuntimeError (503).

**Q23: How does the caching system work?**
A: In-memory `LiveCache` with 1-hour TTL. Keys are `{platform}_{username}`. Expired entries are deleted on access. Used to prevent repeated scraping of the same profile.

**Q24: What is Instagram strict mode?**
A: A Phase D.7.4 policy where Instagram NEVER falls back to the DemoProvider. If all real Instagram providers fail, the system returns a 503 error with `inference_blocked: true`. This ensures Instagram analyses are always based on real data.

**Q25: How is rate limiting handled?**
A: TwitterAPI.io provider implements: thread-safe 5-second minimum interval, Retry-After header parsing, exponential backoff (5s→10s→20s), retries only on 429/5xx errors, and request logging.

### Category 6: Calibration

**Q26: What is the calibration layer?**
A: A post-inference layer that adjusts display labels, confidence, and risk levels based on business rules, without modifying raw model predictions.

**Q27: What calibration rules exist?**
A: Five rules: (1) Low confidence → needs review, (2) Verified + borderline → flag for review, (3) High followers + engagement → reduce bot confidence, (4) Org/gov accounts → dampen confidence, (5) Whitelisted accounts → genuine.

**Q28: Why are raw predictions never modified?**
A: To preserve auditability, research integrity, debugging capability, and compliance. The original model output is always stored and can be compared with the calibrated output.

**Q29: What is the calibration threshold?**
A: Default 0.60, dynamically loaded from `experiments/real_world_validation/best_threshold.json`. If confidence is below this, the prediction is flagged for analyst review.

**Q30: What accounts are in the whitelist?**
A: `trusted_accounts.json` contains: elonmusk, openai, nasa, github, whitehouse, google, microsoft, cdcgov, isro, cristiano, mrbeast, humansofny.

### Category 7: Explainable AI

**Q31: What is SHAP and why use it?**
A: SHAP (SHapley Additive exPlanations) is a game-theoretic approach to feature attribution. It computes each feature's contribution to the prediction by averaging over all possible feature coalitions. Used because CatBoost natively supports ShapValues output.

**Q32: What is the difference between global and local explanations?**
A: Global explanation shows feature importance across all predictions (using `get_feature_importance()`). Local explanation shows which features drove a specific prediction (using `ShapValues`).

**Q33: What are the top contributing features globally?**
A: From the SHAP analysis: follower_following_ratio (0.85), tweets_per_day (0.72), account_age_days (0.65), clustering_coefficient (0.58), engagement_ratio (0.52).

**Q34: How does SHAP integrate with the dashboard?**
A: The top 5 SHAP features are displayed as a horizontal bar chart in the Investigation Page, color-coded red (pushes toward bot) and green (pushes toward genuine). They also appear in the PDF report.

**Q35: What is the behavioral narrative?**
A: A human-readable summary generated from feature values and SHAP factors, explaining in plain English why the account was classified a certain way.

### Category 8: Database & Reports

**Q36: What database is used and why?**
A: SQLite3 for zero-configuration operation, WAL mode for read concurrency, and file-based portability.

**Q37: What tables exist in the database?**
A: Three main tables: `investigations` (full forensic records), `prediction_history` (lightweight history), `exported_reports` (report tracking), and `system_logs` (event logging).

**Q38: What sections does the PDF report contain?**
A: Cover header, Executive Summary, Profile Information, Detection Result, Model Contributions, SHAP Feature Impact, Behavioral Summary, Live Data Verification, Warnings. Footer on every page.

**Q39: What does the CSV report contain?**
A: Single-row flat export with investigation_id, platform, username, prediction, display_label, confidence, risk_level, followers, following, posts, verified, sources.

**Q40: Where are report files stored?**
A: PDFs in `storage/reports/pdf/`, CSVs in `storage/reports/csv/`, SHAP chart images in `storage/reports/assets/`.

### Category 9: Frontend

**Q41: What pages does the frontend have?**
A: Landing, Dashboard (Overview), Investigation (live analysis), History (detections + reports), XAI (global SHAP), Performance (metrics), Graph Intelligence, Analytics, Monitoring.

**Q42: How does the frontend communicate with the backend?**
A: Via `fetch()` HTTP calls to `http://localhost:8000`. No API proxy in development — CORS middleware on the backend handles cross-origin requests.

**Q43: What happens during the 7-step analysis animation?**
A: The frontend shows: (1) Fetching live profile, (2) Behavioral intelligence, (3) Temporal patterns, (4) Semantic indicators, (5) Feature validation, (6) CatBoost inference, (7) SHAP explanation — while the real inference runs concurrently.

**Q44: How are SHAP values visualized?**
A: As a horizontal bar chart with animated bars. Positive contributions (toward bot) are red, negative (toward genuine) are green. A zero-axis line separates the two directions.

### Category 10: Deployment & DevOps

**Q45: How is SpamBot.ai deployed?**
A: Via Docker Compose with two services: backend (FastAPI/Uvicorn) and frontend (Nginx-served React build). Command: `docker-compose up --build -d`.

**Q46: What ports does the system use?**
A: Backend on 8000, Frontend on 80 (production) or 5173 (development).

**Q47: What are the prerequisites for running SpamBot.ai?**
A: Python 3.9+, Node.js 18+, Docker & Docker Compose (optional). API keys for Apify and/or TwitterAPI.io (optional — demo mode works without).

**Q48: How do you run the system in development mode?**
A: Two terminals: (1) `cd backend && .\venv\Scripts\Activate.ps1 && uvicorn api.main:app --reload`, (2) `cd frontend && npm run dev`.

### Category 11: Research & Methodology

**Q49: What datasets were used for training?**
A: Cresci-2015 (5 sub-datasets), Cresci-2017 (genuine + 3 bot types + 4 traditional spam types), and Twibot-20 — totaling 12,737 accounts.

**Q50: What are the key research contributions of SpamBot.ai?**
A: (1) Hybrid tri-modal ensemble architecture, (2) Cross-platform unified feature schema, (3) Lightweight proxy ensemble for real-time inference, (4) Calibration-driven false positive reduction, (5) Integrated SHAP explainability, (6) Real-time provider chain with fallback, (7) Professional forensic report generation.

**Q51: How does SpamBot.ai compare to existing bot detection tools?**
A: Most existing tools use either single-model ML (e.g., Botometer) or simple rule-based heuristics. SpamBot.ai's tri-modal approach catches bots that evade any single detection method, and its explainability layer provides transparency that competitors lack.

**Q52: What are the limitations of SpamBot.ai?**
A: (1) Requires API keys for live data (Apify, TwitterAPI.io), (2) Heavyweight training pipeline (BERT/GNN requires GPU), (3) CatBoost-only live inference (proxies for BERT/GNN), (4) SQLite not suitable for high-volume production, (5) Instagram data collection restricted by platform policies.

**Q53: How could SpamBot.ai be extended?**
A: (1) Add more platforms (TikTok, YouTube, Facebook), (2) Full BERT/GNN inference in production (with GPU), (3) Real-time monitoring with alerts, (4) Network-level investigation (botnet detection), (5) API for programmatic access, (6) Multi-language text support.

**Q54: How do you handle class imbalance in training?**
A: Stratified train-test splits preserve class distributions. CatBoost handles imbalance via its internal weighting. The evaluation uses macro F1 (not accuracy) to ensure all classes are weighted equally.

**Q55: What is the inference latency?**
A: Typically 500-3000ms depending on provider response time. CatBoost inference itself is <50ms. Most latency comes from the API calls to Apify/TwitterAPI.

---

## 25. Complete Project Summary

SpamBot.ai is a full-stack hybrid AI cybersecurity platform that detects malicious social media accounts by combining three complementary machine learning paradigms: CatBoost (gradient-boosted decision trees for behavioral pattern analysis), DistilBERT (transformer-based language model for semantic content analysis), and GraphSAGE (graph neural network for structural network analysis).

**How it works**: A user enters a social media handle or URL, and the system executes a real-time pipeline: input parsing → live data collection via Apify/TwitterAPI providers → feature engineering (28 behavioral, temporal, text, and graph features) → CatBoost inference → lightweight ensemble voting → calibration layer → SHAP explainability → database persistence → dashboard visualization. Results can be exported as professional PDF forensic reports or structured CSV files.

**Architecture**: The Python/FastAPI backend handles all ML inference, data collection, and report generation. The React/TypeScript frontend provides an interactive dashboard with pages for live investigation, history browsing, global SHAP explainability, performance metrics, and report management. SQLite provides zero-configuration persistence.

**Performance**: The meta-ensemble achieves 97.8% macro F1, 98.2% precision, 97.5% recall, and 0.991 ROC-AUC on a unified test set drawn from three benchmark datasets (Cresci-2015, Cresci-2017, Twibot-20) with 12,737 accounts across 4 classes (genuine_user, fake_follower, social_spambot, traditional_spambot).

**Key innovations**: (1) Hybrid tri-modal ensemble combining behavioral, semantic, and structural signals; (2) Cross-platform unified feature schema working for both Twitter and Instagram; (3) Lightweight proxy ensemble for real-time inference without GPU; (4) 5-rule calibration system reducing false positives while preserving raw model integrity; (5) Integrated SHAP explainability with human-readable forensic narratives; (6) Multi-tier provider chain with graceful degradation; (7) Automated generation of professional forensic PDF reports.

**Deployment**: Docker Compose with FastAPI/React containers. Development mode uses Vite hot-reload for the frontend and Uvicorn auto-reload for the backend.

SpamBot.ai represents a significant advancement in third-party social bot detection, providing transparent, explainable, and forensically rigorous analysis that is accessible through an intuitive web interface.
