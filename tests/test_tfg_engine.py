# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Aureka AI Research
"""The TFG engine's update rules and its configuration, on a quadratic energy."""

import math

import pytest
import torch

from opendde.tfg import TFGEngine, parse_tfg_config
from opendde.tfg.config import (
    ExponentialInterpolation,
    TFGConfig,
    default_guidance_config,
)
from tests.test_generator_tfg import _MockGeoPotential  # noqa: F401  registers it

WEIGHT = 0.01


def guidance(**overrides):
    cfg = {
        "enable": True,
        "rho": 0.0,
        "mu": 0.0,
        "mc": {"std": 0.0, "batch": 1},
        "steps": {"tfg_outer": 1, "tfg_inner": 1, "projection_outer": 0},
        "terms": {"_MockGeoPotential": {"interval": 1, "weight": WEIGHT}},
    }
    cfg.update(overrides)
    return parse_tfg_config(cfg)


def step(cfg, x, calls=None):
    """One engine step with the denoiser x0 = 0.9 x_t and no added noise."""

    def denoise(*, x_noisy, **_kwargs):
        if calls is not None:
            calls.append(1)
        return 0.9 * x_noisy

    t_hat = torch.full(x.shape[:-2], T_HAT)
    c_tau = torch.full(x.shape[:-2], C_TAU)
    return TFGEngine(cfg, device=x.device, dtype=x.dtype).step(
        denoise,
        x=x,
        t_hat=t_hat,
        c_tau=c_tau,
        step_scale_eta=1.5,
        step_i=0,
        num_diffusion_steps=10,
        input_feature_dict={},
        s_inputs=None,
        s_trunk=None,
        z_trunk=None,
        pair_z=None,
        p_lm=None,
        c_l=None,
        chunk_size=None,
        enable_efficient_fusion=False,
    )


T_HAT, C_TAU = 2.0, 1.0
X = torch.randn(2, 5, 3, generator=torch.Generator().manual_seed(0))


def euler(x_t, x0):
    """The sampler's update x_t + eta (c_tau - t_hat) (x_t - x0) / t_hat."""
    return x_t + 1.5 * (C_TAU - T_HAT) * (x_t - x0) / T_HAT


def test_without_guidance_the_step_is_the_plain_update():
    torch.testing.assert_close(step(guidance(), X), euler(X, 0.9 * X))


def test_rho_shifts_x_t_along_the_gradient_through_the_denoiser():
    rho = 3.0
    # log p = -WEIGHT |0.9 x|^2, so d log p / dx = -1.62 WEIGHT x
    x_t = X + rho * -1.62 * WEIGHT * X
    torch.testing.assert_close(step(guidance(rho=rho), X), euler(x_t, 0.9 * x_t))


@pytest.mark.parametrize("term", [{"interval": 1, "weight": 0.0}, {"interval": 0}])
def test_rho_without_an_active_weighted_term_is_the_plain_update(term):
    cfg = guidance(rho=3.0, terms={"_MockGeoPotential": term})
    torch.testing.assert_close(step(cfg, X), euler(X, 0.9 * X))


def test_mu_refines_x0_by_gradient_ascent_on_log_p():
    mu, inner = 0.5, 3
    x0 = 0.9 * X
    for _ in range(inner):
        x0 = x0 - mu * 2 * WEIGHT * x0
    cfg = guidance(mu=mu, steps={"tfg_outer": 1, "tfg_inner": inner})
    torch.testing.assert_close(step(cfg, X), euler(X, x0))


def test_monte_carlo_estimate_with_vanishing_noise_matches_the_exact_gradient():
    exact = step(guidance(rho=3.0, mu=0.5), X)
    mc = step(guidance(rho=3.0, mu=0.5, mc={"std": 1e-7, "batch": 4}), X)
    torch.testing.assert_close(mc, exact, atol=1e-5, rtol=0)


def test_outer_steps_repeat_the_denoiser_calls():
    calls = []
    step(guidance(rho=1.0, steps={"tfg_outer": 3, "tfg_inner": 0}), X, calls)
    assert len(calls) == 3 * 2  # per outer step: one with gradient, one without


def test_schedules_vary_weights_and_parameters_over_time():
    cfg = guidance(
        terms={
            "_MockGeoPotential": {
                "interval": 1,
                "weight": {
                    "type": "exp_interpolation",
                    "start": 1,
                    "end": 0,
                    "alpha": 3,
                },
                "scale": {"type": "const", "value": 2.0},
            }
        }
    )
    term = cfg.terms[0]
    assert isinstance(term.weight, ExponentialInterpolation)
    assert term.weight(0.0) == 1.0 and term.weight(1.0) == 0.0
    assert term.weight(0.5) == pytest.approx(
        1 - (math.exp(1.5) - 1) / (math.exp(3) - 1)
    )
    x = torch.ones(1, 2, 3)
    assert float(term.energy(x, {}, 0.0)) == pytest.approx(2.0 * 6.0)


def test_unknown_parameters_and_malformed_schedules_are_refused():
    with pytest.raises(KeyError, match="has no parameter"):
        guidance(terms={"_MockGeoPotential": {"weight": 1.0, "scael": 2.0}})
    with pytest.raises(ValueError, match="Unknown schedule type"):
        guidance(terms={"_MockGeoPotential": {"weight": {"type": "linear"}}})


def test_the_defaults_have_one_source():
    parsed = parse_tfg_config(default_guidance_config())
    defaults = TFGConfig()
    for field in ("enable", "rho", "mu", "eps_std", "eps_batch", "outer_steps"):
        assert getattr(parsed, field) == getattr(defaults, field)
    assert parsed.inner_steps == defaults.inner_steps
    assert parsed.log_last_step_energy == defaults.log_last_step_energy
    assert parsed.rigid == defaults.rigid
    partial = parse_tfg_config({"mu": 0.3})
    assert partial.inner_steps == defaults.inner_steps and partial.mu == 0.3
