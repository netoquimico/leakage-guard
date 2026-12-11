"""leakage-guard: detect data leakage in chemometrics / pharma ML validation."""
from .checks import (
    check_group_overlap,
    check_duplicates,
    check_optimism_gap,
    audit,
    Finding,
)

__all__ = ["check_group_overlap", "check_duplicates", "check_optimism_gap", "audit", "Finding"]
__version__ = "0.1.0"
