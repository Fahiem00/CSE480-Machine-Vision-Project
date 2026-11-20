"""
Data loading, annotation parsing, and split management for Oxford-IIIT Pet dataset.
"""

from .dataset import OxfordPetDataset, BREED_NAMES, ID_TO_BREED, BREED_TO_ID, ID_TO_SPECIES
from .splits import create_stratified_splits, load_split, verify_splits

__all__ = [
    "OxfordPetDataset",
    "BREED_NAMES",
    "ID_TO_BREED",
    "BREED_TO_ID",
    "ID_TO_SPECIES",
    "create_stratified_splits",
    "load_split",
    "verify_splits",
]
