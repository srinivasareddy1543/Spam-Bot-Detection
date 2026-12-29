"""
Prediction history — lightweight record per prediction event.
Optimized for fast reads in the history dashboard.
"""
import uuid
from datetime import datetime
from sqlalchemy import Column, String, Float, DateTime, ForeignKey, Index
from database.base import Base


class PredictionHistory(Base):
    __tablename__ = "prediction_history"

    id              = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    investigation_id = Column(String(36), ForeignKey("investigations.id", ondelete="CASCADE"), nullable=True)
    username        = Column(String(100), nullable=False, index=True)
    platform        = Column(String(30), nullable=False, default="twitter")
    prediction      = Column(String(50), nullable=False)
    confidence      = Column(Float, nullable=False)
    risk_level      = Column(String(100), nullable=False)
    provider_source = Column(String(50), nullable=True)
    created_at      = Column(DateTime, default=datetime.utcnow, index=True)

    # Composite index for common dashboard queries
    __table_args__ = (
        Index("idx_prediction_created", "prediction", "created_at"),
        Index("idx_risk_level", "risk_level"),
    )

    def to_dict(self):
        return {
            "id":               self.id,
            "investigation_id": self.investigation_id,
            "username":         self.username,
            "platform":         self.platform,
            "platform":         self.platform,
            "prediction":       self.prediction,
            "confidence":       self.confidence,
            "risk_level":       self.risk_level,
            "provider_source":  self.provider_source,
            "created_at":       self.created_at.isoformat() if self.created_at else None,
        }
