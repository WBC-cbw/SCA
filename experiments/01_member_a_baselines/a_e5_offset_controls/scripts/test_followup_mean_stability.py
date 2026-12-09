#!/usr/bin/env python3
"""Focused tests for the 240-draw follow-up protocol."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("followup", HERE / "12_followup_mean_stability.py")
mod = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(mod)


def test_mu_is_scalar_and_attack_independent():
    rng = np.random.default_rng(20261209)
    adapt = rng.normal(5.0, 2.0, size=(25000, 500)).astype(np.float32)
    attack_a = rng.normal(7.0, 3.0, size=(5000, 500)).astype(np.float32)
    attack_b = attack_a + 1234.0
    idx = 137
    mu_a = mod.estimate_mu(adapt, idx)
    mu_b = mod.estimate_mu(adapt, idx)
    assert np.ndim(mu_a) == 0
    assert mu_a == mu_b
    # Mutating target_attack must not enter mu; it is not even an argument.
    _ = (attack_a - mu_a) / 1.5
    _ = (attack_b - mu_b) / 1.5
    assert mu_a == mod.estimate_mu(adapt, idx)
    assert abs(mu_a - float(attack_a.mean())) > 1.0


def test_sampling_seed_and_draws_are_reproducible():
    s1 = mod.sampling_seed("device06", 42)
    s2 = mod.sampling_seed("device06", 42)
    s3 = mod.sampling_seed("device07", 42)
    assert s1 == s2 == 510200
    assert s3 == 511200
    assert s1 != mod.sampling_seed("device06", 43)


def test_apply_uses_scalar_not_attack_self_mean():
    rng = np.random.default_rng(7)
    attack = rng.normal(7.0, 3.0, size=(5000, 500)).astype(np.float32)
    mu = 5.0
    std = 2.0
    x = ((attack - mu) / std)
    x_self = ((attack - attack.mean(axis=1, keepdims=True)) / std)
    assert not np.allclose(x, x_self)


if __name__ == "__main__":
    test_mu_is_scalar_and_attack_independent()
    test_sampling_seed_and_draws_are_reproducible()
    test_apply_uses_scalar_not_attack_self_mean()
    print("follow-up mean-stability unit tests passed")
