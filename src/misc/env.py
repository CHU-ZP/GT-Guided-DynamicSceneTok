import os

_TRUE_VALUES = {"1", "true", "yes", "on", "debug"}


def env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in _TRUE_VALUES
