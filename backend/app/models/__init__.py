from sqlalchemy import inspect, text
from sqlalchemy.engine import Engine

from app.core.database import Base
from app.models.evaluation import METRIC_FIELDS, AuditEvaluation, Evaluation
from app.models.experiment import ExperimentRun
from app.models.feedback import Feedback
from app.models.paper import Chunk, Paper
from app.models.query import MODES, Citation, QueryRecord, RetrievedChunk
from app.models.ranker import RankerModel
from app.models.search_cache import ArxivSearchCache
from app.models.weights import WeightSnapshot

__all__ = [
    "METRIC_FIELDS",
    "ArxivSearchCache",
    "AuditEvaluation",
    "MODES",
    "Chunk",
    "Citation",
    "Evaluation",
    "ExperimentRun",
    "Feedback",
    "Paper",
    "QueryRecord",
    "RankerModel",
    "RetrievedChunk",
    "WeightSnapshot",
    "create_tables",
]


def _column_ddl(column, dialect) -> str:
    ddl = f'ALTER TABLE "{column.table.name}" ADD COLUMN "{column.name}" {column.type.compile(dialect=dialect)}'
    if column.server_default is not None:
        ddl += f" DEFAULT {column.server_default.arg}"
    return ddl


def add_missing_columns(engine: Engine) -> list[str]:
    inspector = inspect(engine)
    added = []
    with engine.begin() as connection:
        for table in Base.metadata.sorted_tables:
            if not inspector.has_table(table.name):
                continue
            existing = {column["name"] for column in inspector.get_columns(table.name)}
            for column in table.columns:
                if column.name not in existing:
                    connection.execute(text(_column_ddl(column, engine.dialect)))
                    added.append(f"{table.name}.{column.name}")
    return added


def create_tables(engine: Engine) -> None:
    Base.metadata.create_all(engine)
    add_missing_columns(engine)
