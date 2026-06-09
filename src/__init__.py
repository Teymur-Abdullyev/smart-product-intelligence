"""Smart Product Intelligence -- shared source package."""
from . import data, models, utils  # noqa: F401

# `llm` is optional (needs transformers); import lazily-safe.
try:
    from . import llm  # noqa: F401
except Exception:  # pragma: no cover
    llm = None

__all__ = ["data", "models", "utils", "llm"]
