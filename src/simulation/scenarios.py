"""Scenarios and dynamic regime-switching parameterization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class ScenarioConfig:
    """Configuration for a market-making stress or tournament scenario."""

    name: str
    title: str
    description: str
    num_steps: int = 800
    initial_price: float = 100.0
    base_vol: float = 0.0008
    jump_prob: float = 0.015
    jump_std: float = 0.006
    noise_rate: float = 2.4
    sniper_intensity: float = 0.25
    spoofer_intensity: float = 0.15
    predator_burst_prob: float = 0.03
    flash_shock_step: int | None = None
    flash_shock_pct: float = 0.0
    regime_switching: bool = False
    maker_fee_bps: float = -0.5
    taker_fee_bps: float = 2.0
    seed: int = 101


SCENARIOS: dict[str, ScenarioConfig] = {
    "balanced_flow": ScenarioConfig(
        name="balanced_flow",
        title="Calm Balanced Retail Flow",
        description="Predominantly uninformed two-sided retail order flow with low toxicity.",
        num_steps=700,
        base_vol=0.00009,
        jump_prob=0.004,
        jump_std=0.0006,
        noise_rate=4.0,
        sniper_intensity=0.05,
        spoofer_intensity=0.05,
        predator_burst_prob=0.005,
        seed=101,
    ),
    "informed_sniper_storm": ScenarioConfig(
        name="informed_sniper_storm",
        title="Informed Adverse-Selection Sniper Storm",
        description="Frequent fundamental jumps paired with aggressive informed snipers picking off stale quotes.",
        num_steps=750,
        base_vol=0.00015,
        jump_prob=0.05,
        jump_std=0.0014,
        noise_rate=3.0,
        sniper_intensity=0.80,
        spoofer_intensity=0.10,
        predator_burst_prob=0.04,
        seed=202,
    ),
    "spoofer_layering_attack": ScenarioConfig(
        name="spoofer_layering_attack",
        title="Spoofing & Layering Manipulation Attack",
        description="Adversarial spoofers layer fake L2 depth, cancel rapidly, and trade the opposite side.",
        num_steps=700,
        base_vol=0.00011,
        jump_prob=0.015,
        jump_std=0.0008,
        noise_rate=3.2,
        sniper_intensity=0.25,
        spoofer_intensity=0.85,
        predator_burst_prob=0.02,
        seed=303,
    ),
    "toxic_predator_sweeps": ScenarioConfig(
        name="toxic_predator_sweeps",
        title="Hawkes Toxic Predator Sweep Bursts",
        description="Clustered correlated directional sweeps creating extreme VPIN toxicity spikes.",
        num_steps=750,
        base_vol=0.00014,
        jump_prob=0.025,
        jump_std=0.0011,
        noise_rate=2.8,
        sniper_intensity=0.45,
        spoofer_intensity=0.20,
        predator_burst_prob=0.10,
        seed=404,
    ),
    "flash_crash_cascade": ScenarioConfig(
        name="flash_crash_cascade",
        title="Flash Crash & Liquidity Vacuum",
        description="Severe sudden downward shock followed by volatility clustering and toxic sell pressure.",
        num_steps=700,
        base_vol=0.00015,
        jump_prob=0.03,
        jump_std=0.0012,
        noise_rate=3.0,
        sniper_intensity=0.55,
        spoofer_intensity=0.20,
        predator_burst_prob=0.06,
        flash_shock_step=250,
        flash_shock_pct=-0.012,
        seed=505,
    ),
    "mixed_adversarial_live": ScenarioConfig(
        name="mixed_adversarial_live",
        title="Yubi Bonus Track: Multi-Regime Live Final",
        description="Dynamic regime-switching arena alternating between balanced, sniper, spoof, and sweep regimes.",
        num_steps=1000,
        base_vol=0.00013,
        jump_prob=0.025,
        jump_std=0.0011,
        noise_rate=3.4,
        sniper_intensity=0.45,
        spoofer_intensity=0.45,
        predator_burst_prob=0.05,
        flash_shock_step=620,
        flash_shock_pct=-0.009,
        regime_switching=True,
        seed=777,
    ),
}


def generate_random_scenario(seed: int, num_steps: int = 600) -> ScenarioConfig:
    """Create an out-of-sample randomized stress scenario from a seed."""
    rng = np.random.default_rng(seed)
    return ScenarioConfig(
        name=f"oos_random_{seed}",
        title=f"Out-of-Sample Stress #{seed}",
        description="Randomized out-of-sample adversarial parameters.",
        num_steps=num_steps,
        initial_price=float(rng.uniform(70.0, 180.0)),
        base_vol=float(rng.uniform(0.00008, 0.00018)),
        jump_prob=float(rng.uniform(0.01, 0.05)),
        jump_std=float(rng.uniform(0.0006, 0.0015)),
        noise_rate=float(rng.uniform(2.6, 4.2)),
        sniper_intensity=float(rng.uniform(0.15, 0.80)),
        spoofer_intensity=float(rng.uniform(0.10, 0.80)),
        predator_burst_prob=float(rng.uniform(0.01, 0.09)),
        flash_shock_step=int(rng.integers(150, num_steps - 150)),
        flash_shock_pct=float(rng.choice([-1.0, 1.0]) * rng.uniform(0.005, 0.012)),
        regime_switching=bool(rng.integers(0, 2)),
        seed=seed,
    )
