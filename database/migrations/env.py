import os
import sys
from pathlib import Path
from logging.config import fileConfig

from sqlalchemy import engine_from_config, pool
from alembic import context

# Ensure project root is on sys.path before any app imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

# Bootstrap env-file loading (same logic as config/settings.py)
try:
    from dotenv import load_dotenv
    _base_dir = Path(__file__).resolve().parent.parent.parent
    _env = os.environ.get("ENVIRONMENT", "development")
    for _candidate in [_base_dir / ".env", _base_dir / f".env.{_env}"]:
        if _candidate.exists():
            load_dotenv(_candidate, override=True)
except ImportError:
    pass

from database.models import Base
from config.settings import get_settings

config = context.config
settings = get_settings()

# Resolve relative SQLite path to absolute so Alembic can find the file
db_url = settings.DATABASE_URL
if db_url.startswith("sqlite:///") and not db_url.startswith("sqlite:///:memory:"):
    path_part = db_url[len("sqlite:///"):].lstrip("./\\")
    _base_dir = Path(__file__).resolve().parent.parent.parent
    db_url = f"sqlite:///{_base_dir / path_part}"

config.set_main_option("sqlalchemy.url", db_url)

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
