"""P3 regressions: BOUNDED_HILL is the default; ORIGINAL remains reproducible."""

import numpy as np

from emo_ai.escalation import EscalationConfig, ModulationLaw, compute_modulated_primary_params
from emo_ai.primary_dynamics import PrimaryConfig
from emo_ai.state import ArchitectureType


def test_p3_bounded_hill_is_the_default_modulation_law():
    cfg = EscalationConfig()
    assert cfg.modulation_law == ModulationLaw.BOUNDED_HILL
    assert np.all(cfg.delta_lambda_max == 0.50)
    assert np.all(cfg.delta_kappa_max == 0.60)
    assert cfg.k_sat_lambda == 0.35
    assert cfg.k_sat_kappa == 0.25
    assert cfg.hill_n == 1.0


def test_p3_default_hill_is_monotone_positive_and_within_3_2x_gain_ceiling():
    primary = PrimaryConfig(lambda_0=np.full(6, 0.05), kappa_0=np.full(6, 0.20))
    cfg = EscalationConfig()
    B = np.full(6, 0.2)
    previous_lam = primary.lambda_0.copy()
    previous_kap = primary.kappa_0.copy()
    for p in np.linspace(0.0, 1.0, 101):
        lam, kap, _, _ = compute_modulated_primary_params(
            primary, B, np.array([p]), ArchitectureType.B1, 0, cfg
        )
        assert np.all(lam > 0.0)
        assert np.all(kap >= primary.kappa_0)
        assert np.all(lam <= previous_lam + 1e-14)
        assert np.all(kap >= previous_kap - 1e-14)
        relative_gain = (kap / lam) / (primary.kappa_0 / primary.lambda_0)
        assert np.all(relative_gain <= 3.2 + 1e-12)
        previous_lam, previous_kap = lam, kap


def test_p3_original_law_remains_explicitly_reproducible():
    primary = PrimaryConfig(lambda_0=np.full(6, 0.05), kappa_0=np.full(6, 0.20))
    cfg = EscalationConfig(modulation_law=ModulationLaw.ORIGINAL)
    P = np.array([0.7])
    lam, kap, _, _ = compute_modulated_primary_params(
        primary, np.full(6, 0.2), P, ArchitectureType.B1, 0, cfg
    )
    expected_lam = primary.lambda_0 / (1.0 + cfg.mod_lambda * 0.7)
    expected_kap = primary.kappa_0 * (1.0 + cfg.mod_kappa * 0.7)
    assert np.array_equal(lam, expected_lam)
    assert np.array_equal(kap, expected_kap)


def test_p3_alternative_modulation_laws_remain_selectable():
    assert {ModulationLaw.ORIGINAL, ModulationLaw.MICHAELIS_MENTEN,
            ModulationLaw.EXP_SATURATING, ModulationLaw.BOUNDED_HILL} == set(ModulationLaw)