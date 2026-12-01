
import os

from dotenv import load_dotenv
from sqlalchemy import create_engine, text


def get_engine():
    """Create a PostgreSQL SQLAlchemy engine."""

    load_dotenv()

    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise RuntimeError(
            "DATABASE_URL is missing. "
            "Create a .env file using .env.example."
        )

    if not database_url.startswith(
        "postgresql+psycopg://"
    ):
        raise ValueError(
            "Expected a PostgreSQL psycopg connection URL."
        )

    return create_engine(
        database_url,
        pool_pre_ping=True,
    )


def test_connection():
    """Verify connectivity to PostgreSQL."""

    engine = get_engine()

    try:
        with engine.connect() as connection:
            version = connection.execute(
                text("SELECT version()")
            ).scalar()

            print("Connected to PostgreSQL")
            print(version)
    finally:
        engine.dispose()


if __name__ == "__main__":
    test_connection()
