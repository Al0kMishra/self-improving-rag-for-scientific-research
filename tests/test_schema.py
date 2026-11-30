import sqlite3

from sqlalchemy import inspect

from app.core.database import create_db_engine
from app.models import create_tables


def test_create_tables_adds_columns_to_an_existing_database(tmp_path):
    path = tmp_path / "old.db"
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE retrieved_chunks (id INTEGER PRIMARY KEY, query_id INTEGER, chunk_id VARCHAR(64),
            rank INTEGER, similarity FLOAT, semantic_score FLOAT, recency_score FLOAT, feedback_score FLOAT,
            final_score FLOAT, judged_relevance FLOAT);
        INSERT INTO retrieved_chunks VALUES (1, 1, 'p#0', 1, 0.5, 0.5, 0.5, 0.5, 0.5, NULL);
        """
    )
    connection.commit()
    connection.close()

    engine = create_db_engine(f"sqlite:///{path}")
    create_tables(engine)
    columns = {c["name"] for c in inspect(engine).get_columns("retrieved_chunks")}
    assert {"features", "explored", "propensity"} <= columns
    with engine.connect() as conn:
        explored, propensity = conn.exec_driver_sql("SELECT explored, propensity FROM retrieved_chunks").one()
    assert (explored, propensity) == (0, 1.0)
    assert inspect(engine).has_table("ranker_models")
