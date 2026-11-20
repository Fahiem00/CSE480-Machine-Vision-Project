"""
Feature selection exports.
"""

from .mrmr import run_mrmr_selection, count_selected_by_method

__all__ = [
    "run_mrmr_selection",
    "count_selected_by_method",
]
