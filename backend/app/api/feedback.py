from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_db, get_services
from app.models import Feedback, QueryRecord
from app.schemas.feedback import FeedbackCreate, FeedbackOut
from app.services.container import Services

router = APIRouter(prefix="/feedback", tags=["feedback"])


@router.post("", response_model=FeedbackOut, status_code=status.HTTP_201_CREATED)
def create_feedback(
    payload: FeedbackCreate,
    db: Session = Depends(get_db),
    services: Services = Depends(get_services),
) -> FeedbackOut:
    record = db.get(QueryRecord, payload.query_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"query {payload.query_id} not found")
    if record.status != "completed":
        raise HTTPException(status_code=409, detail="feedback is only accepted for completed queries")
    shown = {r.chunk_id for r in record.retrieved if not r.explored}
    if payload.chunk_id is not None and payload.chunk_id not in shown:
        raise HTTPException(status_code=422, detail=f"chunk {payload.chunk_id} was not retrieved for this query")

    target = Feedback.chunk_id.is_(None) if payload.chunk_id is None else Feedback.chunk_id == payload.chunk_id
    feedback = db.scalars(
        select(Feedback).where(Feedback.query_id == payload.query_id, target).order_by(Feedback.id)
    ).first()
    changed = feedback is None or feedback.rating != payload.rating
    if feedback is None:
        feedback = Feedback(**payload.model_dump())
        db.add(feedback)
    else:
        feedback.rating = payload.rating
        feedback.comment = payload.comment if payload.comment is not None else feedback.comment
    db.commit()
    if changed:
        services.adapter.on_feedback(db, record, payload.rating, payload.chunk_id)
        if payload.chunk_id is not None and record.mode == "proposed":
            services.trainer.maybe_train(db, record.experiment_run)
    return FeedbackOut.model_validate(feedback)
