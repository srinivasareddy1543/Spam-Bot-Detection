"""System event logs model — records key pipeline events."""
import uuid
from datetime import datetime
from sqlalchemy import Column, String, Text, DateTime
from database.base import Base


class SystemLog(Base):
    __tablename__ = "system_logs"

    id         = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    level      = Column(String(10), nullable=False, default="INFO", index=True)  # INFO | WARNING | ERROR
    event      = Column(String(100), nullable=False)
    message    = Column(Text, nullable=True)
    username   = Column(String(100), nullable=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    def to_dict(self):
        return {
            "id":         self.id,
            "level":      self.level,
            "event":      self.event,
            "message":    self.message,
            "username":   self.username,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
