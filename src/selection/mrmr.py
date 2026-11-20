"""
Section 6: Feature Selection with mRMR.
Uses mrmr-selection library (mrmr_classif) fitted strictly on TRAIN data.
Evaluates k in {20, 50, 100} on VAL.
"""

import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from mrmr import mrmr_classif


def run_mrmr_selection(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: List[str],
    max_k: int = 100,
    relevance: str = "f",
    redundancy: str = "c",
    denominator: str = "mean",
    n_jobs: int = -1,
) -> Tuple[List[str], List[int], float]:
    """
    Fits mRMR feature selection on TRAIN features.
    
    Algorithm details:
    - Package: mrmr-selection (version 0.2.8)
    - Relevance measure: ANOVA F-statistic (relevance='f') between each continuous feature and class label
    - Redundancy measure: Absolute Pearson correlation (redundancy='c') among candidate features
    - Combination: Ratio quotient form (relevance / average redundancy)
    
    Args:
        X_train: Training feature matrix (N_train, D).
        y_train: Training labels (N_train,).
        feature_names: List of all D feature column names.
        max_k: Maximum number of features to rank (default: 100).
        
    Returns:
        selected_feature_names: List of top max_k selected feature names in ranked order.
        selected_indices: List of column indices in original matrix.
        selection_time: Elapsed time in seconds.
    """
    df_X = pd.DataFrame(X_train, columns=feature_names)
    s_y = pd.Series(y_train, name="target")

    t0 = time.perf_counter()
    selected_names = mrmr_classif(
        df_X,
        s_y,
        K=max_k,
        relevance=relevance,
        redundancy=redundancy,
        denominator=denominator,
        n_jobs=n_jobs,
        show_progress=True,
    )
    elapsed = time.perf_counter() - t0

    name_to_idx = {name: idx for idx, name in enumerate(feature_names)}
    selected_indices = [name_to_idx[name] for name in selected_names]

    return selected_names, selected_indices, elapsed


def count_selected_by_method(
    selected_names: List[str],
    feature_dictionary_columns: List[Dict[str, Any]],
) -> Dict[str, int]:
    """
    Analyzes the breakdown of selected features by feature method.
    """
    name_to_method = {col["name"]: col["method"] for col in feature_dictionary_columns}
    counts: Dict[str, int] = {}
    for name in selected_names:
        method = name_to_method.get(name, "Unknown")
        counts[method] = counts.get(method, 0) + 1
    return counts
