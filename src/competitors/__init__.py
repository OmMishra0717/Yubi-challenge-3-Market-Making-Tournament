"""Competing market-making strategies for the Yubi Market-Making Challenge tournament."""

from src.competitors.baselines import (
    AggressiveUndercutterMM,
    InventorySkewMM,
    NaiveSymmetricMM,
    OBIMomentumMM,
    VanillaAvellanedaStoikovMM,
    build_default_competitors,
)

__all__ = [
    "AggressiveUndercutterMM",
    "InventorySkewMM",
    "NaiveSymmetricMM",
    "OBIMomentumMM",
    "VanillaAvellanedaStoikovMM",
    "build_default_competitors",
]

