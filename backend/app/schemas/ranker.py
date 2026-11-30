from datetime import datetime

from pydantic import BaseModel, ConfigDict


class RankerModelOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    experiment_run: str | None
    status: str
    algorithm: str
    feature_names: list[str]
    coefficients: list[float]
    intercept: float
    examples: int
    queries: int
    metrics: dict
    note: str | None
    created_at: datetime
    activated_at: datetime | None


class RankerStatus(BaseModel):
    enabled: bool
    active: RankerModelOut | None
    labelled_examples: int
    min_examples: int
    min_queries: int
    retrain_every: int
    exploration_per_query: int
    models: list[RankerModelOut]


class TrainRequest(BaseModel):
    experiment_run: str | None = None
    force: bool = False


class TrainResponse(BaseModel):
    promoted: bool
    reason: str
    examples: int
    queries: int
    model: RankerModelOut | None
