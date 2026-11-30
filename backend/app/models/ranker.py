from datetime import datetime

from sqlalchemy import JSON, CheckConstraint, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base, UTCDateTime, utcnow

RANKER_STATUSES = ("active", "rejected", "retired")


class RankerModel(Base):
    __tablename__ = "ranker_models"
    __table_args__ = (CheckConstraint(f"status IN {RANKER_STATUSES}", name="ck_ranker_status"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    experiment_run: Mapped[str | None] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(16))
    algorithm: Mapped[str] = mapped_column(String(32), default="logistic_regression")
    feature_names: Mapped[list[str]] = mapped_column(JSON)
    coefficients: Mapped[list[float]] = mapped_column(JSON)
    intercept: Mapped[float]
    feature_means: Mapped[list[float]] = mapped_column(JSON)
    feature_scales: Mapped[list[float]] = mapped_column(JSON)
    examples: Mapped[int]
    queries: Mapped[int]
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    note: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(UTCDateTime, default=utcnow, index=True)
    activated_at: Mapped[datetime | None] = mapped_column(UTCDateTime)
