"""
Investigation model — stores full forensic analysis results.
One row per analyzed account, keyed by username + timestamp.
"""
import uuid
from datetime import datetime
from sqlalchemy import Column, String, Float, Integer, Text, DateTime, JSON
from database.base import Base


class Investigation(Base):
    __tablename__ = "investigations"

    id              = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    username        = Column(String(100), nullable=False, index=True)
    platform        = Column(String(30), nullable=False, default="twitter")
    prediction      = Column(String(50), nullable=False)
    confidence      = Column(Float, nullable=False)
    risk_level      = Column(String(100), nullable=False)
    
    # Calibration columns (Phase D.10)
    raw_prediction           = Column(String(50), nullable=True)
    raw_confidence           = Column(Float, nullable=True)
    calibrated_display_label = Column(String(100), nullable=True)
    display_confidence       = Column(Float, nullable=True)
    review_required          = Column(Integer, nullable=True, default=0) # 0 for False, 1 for True
    
    # Ensemble breakdown (stored as JSON)
    model_contributions = Column(JSON, nullable=True)
    top_factors         = Column(JSON, nullable=True)
    semantic_signals    = Column(JSON, nullable=True)
    graph_signals       = Column(JSON, nullable=True)
    
    # Narrative
    behavioral_summary  = Column(Text, nullable=True)
    ensemble_narrative  = Column(Text, nullable=True)
    
    # Profile snapshot at time of analysis
    followers_count  = Column(Integer, nullable=True)
    following_count  = Column(Integer, nullable=True)
    statuses_count   = Column(Integer, nullable=True)
    bio_snippet      = Column(String(300), nullable=True)
    
    # Metadata
    provider_source = Column(String(50), nullable=True)
    latency_ms      = Column(Float, nullable=True)
    created_at      = Column(DateTime, default=datetime.utcnow, index=True)

    def to_dict(self):
        return {
            "id":                       self.id,
            "username":                 self.username,
            "platform":                 self.platform,
            "prediction":               self.prediction,
            "confidence":               self.confidence,
            "risk_level":               self.risk_level,
            "raw_prediction":           self.raw_prediction,
            "raw_confidence":           self.raw_confidence,
            "calibrated_display_label": self.calibrated_display_label,
            "display_confidence":       self.display_confidence,
            "review_required":          bool(self.review_required),
            "model_contributions":      self.model_contributions,
            "top_factors":              self.top_factors,
            "semantic_signals":         self.semantic_signals,
            "graph_signals":            self.graph_signals,
            "behavioral_summary":       self.behavioral_summary,
            "ensemble_narrative":       self.ensemble_narrative,
            "followers_count":          self.followers_count,
            "following_count":          self.following_count,
            "statuses_count":           self.statuses_count,
            "bio_snippet":              self.bio_snippet,
            "provider_source":          self.provider_source,
            "latency_ms":               self.latency_ms,
            "created_at":               self.created_at.isoformat() if self.created_at else None,
        }
