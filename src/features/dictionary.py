"""
Feature Dictionary Schema and Feature Matrix Serialization.
Tracks column-level metadata and manages cached .npy matrices.
"""

import json
import os
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


class FeatureDictionaryBuilder:
    """
    Constructs and exports feature_dictionary.json strictly following
    the project specification:
    For every column: index, name, method, how it is computed, preprocessing used, and resolution.
    """

    def __init__(self):
        self.columns: List[Dict[str, Any]] = []

    def add_column(
        self,
        name: str,
        method: str,
        how_computed: str,
        preprocessing_used: str,
        resolution: str,
    ) -> int:
        idx = len(self.columns)
        entry = {
            "index": idx,
            "name": name,
            "method": method,
            "how_computed": how_computed,
            "preprocessing_used": preprocessing_used,
            "resolution": resolution,
        }
        self.columns.append(entry)
        return idx

    def add_columns_batch(
        self,
        names: List[str],
        method: str,
        how_computed_fn_or_str: Union[str, Any],
        preprocessing_used: str,
        resolution: str,
    ) -> None:
        for name in names:
            desc = how_computed_fn_or_str(name) if callable(how_computed_fn_or_str) else how_computed_fn_or_str
            self.add_column(
                name=name,
                method=method,
                how_computed=desc,
                preprocessing_used=preprocessing_used,
                resolution=resolution,
            )

    def to_dict(self) -> Dict[str, Any]:
        methods_count: Dict[str, int] = {}
        for col in self.columns:
            m = col["method"]
            methods_count[m] = methods_count.get(m, 0) + 1

        return {
            "schema_version": "1.0",
            "total_features": len(self.columns),
            "methods_summary": methods_count,
            "columns": self.columns,
        }

    def save_json(self, output_path: str = "features/feature_dictionary.json") -> None:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        data = self.to_dict()
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        print(f"Saved feature dictionary ({len(self.columns)} columns) to {output_path}")


def save_cached_matrix(
    prefix: str,
    split_name: str,
    X: np.ndarray,
    y: np.ndarray,
    image_names: List[str],
    output_dir: str = "features",
) -> None:
    """
    Saves feature matrix and metadata to features directory.
    - {prefix}_{split_name}_features.npy: (N, D) float32 matrix
    - {prefix}_{split_name}_labels.npy: (N,) int64 array
    - {prefix}_{split_name}_names.json: list of image names
    """
    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, f"X_{split_name}_{prefix}.npy"), X.astype(np.float32))
    np.save(os.path.join(output_dir, f"y_{split_name}_{prefix}.npy"), y.astype(np.int64))
    with open(os.path.join(output_dir, f"names_{split_name}_{prefix}.json"), "w", encoding="utf-8") as f:
        json.dump(image_names, f)


def load_cached_matrix(
    prefix: str,
    split_name: str,
    output_dir: str = "features",
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Loads cached feature matrix, labels, and image names."""
    feat_path = os.path.join(output_dir, f"X_{split_name}_{prefix}.npy")
    lbl_path = os.path.join(output_dir, f"y_{split_name}_{prefix}.npy")
    names_path = os.path.join(output_dir, f"names_{split_name}_{prefix}.json")

    X = np.load(feat_path)
    y = np.load(lbl_path)
    with open(names_path, "r", encoding="utf-8") as f:
        names = json.load(f)
    return X, y, names
