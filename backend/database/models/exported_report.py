"""Exported reports tracking model."""
import uuid
from datetime import datetime
from sqlalchemy import Column, String, DateTime, ForeignKey
from database.base import Base


class ExportedReport(Base):
    __tablename__ = "exported_reports"

    id              = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    investigation_id = Column(String(36), ForeignKey("investigations.id", ondelete="SET NULL"), nullable=True)
    username        = Column(String(100), nullable=False)
    format          = Column(String(10), nullable=False, default="pdf")  # pdf | csv
    report_type     = Column(String(10), nullable=True, default="pdf")  # pdf | csv
    file_path       = Column(String(500), nullable=True)
    created_at      = Column(DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            "id":               self.id,
            "investigation_id": self.investigation_id,
            "username":         self.username,
            "format":           self.format,
            "report_type":      self.report_type,
            "file_path":        self.file_path,
            "created_at":       self.created_at.isoformat() if self.created_at else None,
        }
