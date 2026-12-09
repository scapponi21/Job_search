"""Configuration settings for the JOB_Search local collector."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the local job collector service."""

    data_dir: Path
    host: str = "127.0.0.1"
    port: int = 8765

    @property
    def db_path(self) -> Path:
        """Return the DuckDB database file path."""
        return self.data_dir / "jobs.duckdb"

    @property
    def parquet_path(self) -> Path:
        """Return the exported Parquet dataset file path."""
        return self.data_dir / "jobs.parquet"


def get_settings(data_dir: Path | None = None) -> Settings:
    """Build settings from explicit override or environment variables."""
    resolved_dir = data_dir or Path(os.environ.get("JOB_SEARCH_DATA_DIR", "data"))
    host = os.environ.get("JOB_SEARCH_HOST", "127.0.0.1")
    port = int(os.environ.get("JOB_SEARCH_PORT", "8765"))
    return Settings(data_dir=resolved_dir, host=host, port=port)
