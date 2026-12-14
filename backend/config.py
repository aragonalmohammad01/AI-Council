"""Read local secrets without exporting them to the process environment."""

import os
from pathlib import Path

from dotenv import dotenv_values


_ENV_PATH = Path(__file__).resolve().parents[1] / ".env"


def load_local_setting(name: str) -> str | None:
    value = os.getenv(name)
    if value is not None:
        return value
    return dotenv_values(_ENV_PATH, interpolate=False, encoding="utf-8-sig").get(name)
