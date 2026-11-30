from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_app_settings, get_db, get_services
from app.core.config import Settings
from app.models import RankerModel
from app.schemas.ranker import RankerModelOut, RankerStatus, TrainRequest, TrainResponse
from app.services.container import Services
from app.services.ranker import active_model, scope_filter

router = APIRouter(prefix="/ranker", tags=["ranker"])


@router.get("", response_model=RankerStatus)
def ranker_status(
    experiment_run: str | None = None,
    limit: int = Query(50, ge=1, le=500),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_app_settings),
    services: Services = Depends(get_services),
) -> RankerStatus:
    models = db.scalars(
        select(RankerModel)
        .where(scope_filter(RankerModel.experiment_run, experiment_run))
        .order_by(RankerModel.id.desc())
        .limit(limit)
    ).all()
    active = active_model(db, experiment_run)
    return RankerStatus(
        enabled=settings.ranker_enabled,
        active=RankerModelOut.model_validate(active) if active else None,
        labelled_examples=len(services.trainer.collect_examples(db, experiment_run)),
        min_examples=settings.ranker_min_examples,
        min_queries=settings.ranker_min_queries,
        retrain_every=settings.ranker_retrain_every,
        exploration_per_query=settings.exploration_per_query,
        models=[RankerModelOut.model_validate(m) for m in models],
    )


@router.post("/train", response_model=TrainResponse)
def train_ranker(
    payload: TrainRequest,
    db: Session = Depends(get_db),
    services: Services = Depends(get_services),
) -> TrainResponse:
    report = services.trainer.train(db, payload.experiment_run, force=payload.force)
    return TrainResponse(
        promoted=report.trained,
        reason=report.reason,
        examples=report.examples,
        queries=report.queries,
        model=RankerModelOut.model_validate(report.model) if report.model else None,
    )


@router.post("/models/{model_id}/activate", response_model=RankerModelOut)
def activate_model(
    model_id: int,
    db: Session = Depends(get_db),
    services: Services = Depends(get_services),
) -> RankerModelOut:
    model = db.get(RankerModel, model_id)
    if model is None:
        raise HTTPException(status_code=404, detail=f"ranker model {model_id} not found")
    return RankerModelOut.model_validate(services.trainer.activate(db, model))


@router.post("/deactivate", status_code=204)
def deactivate(
    experiment_run: str | None = None,
    db: Session = Depends(get_db),
    services: Services = Depends(get_services),
) -> None:
    services.trainer.deactivate(db, experiment_run)
