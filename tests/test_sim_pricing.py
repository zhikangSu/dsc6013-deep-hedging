"""Ground-truth checks for the simulator and the pricer (week-1 acceptance criteria)."""
import math

import torch

from deephedge.sim.heston import PAPER_HESTON, cir_exact_step, cir_conditional_moments, simulate_heston
from deephedge.pricing.heston_cf import heston_call
from deephedge.pricing.bs import bs_price, bs_delta
from deephedge.instruments.variance_swap import variance_swap_path

DT = 1.0 / 365.0
N_STEPS = 30


def test_cir_exact_moments():
    torch.manual_seed(0)
    p = PAPER_HESTON
    for v0 in (0.0025, 0.04, 0.5):
        v = torch.full((400_000,), v0, dtype=torch.float64)
        v1 = cir_exact_step(v, p, DT)
        mean, var = cir_conditional_moments(v[:1], p, DT)
        assert (v1 >= 0).all()
        assert abs(v1.mean().item() / mean.item() - 1.0) < 0.01
        assert abs(v1.var().item() / var.item() - 1.0) < 0.03


def test_variance_swap_is_martingale():
    torch.manual_seed(1)
    p = PAPER_HESTON
    paths = simulate_heston(p, 200_000, N_STEPS, DT, dtype=torch.float64)
    s2 = variance_swap_path(paths, p, DT, discrete=True)
    # S^2_T equals the realised integrated variance; its mean must equal S^2_0 = L(0, v0)
    assert abs(s2[:, -1].mean().item() / s2[0, 0].item() - 1.0) < 0.02
    # and S itself is (approximately) a martingale
    assert abs(paths["S"][:, -1].mean().item() / p.s0 - 1.0) < 0.005


def test_heston_cf_reduces_to_black_scholes_when_vol_of_vol_vanishes():
    from deephedge.sim.heston import HestonParams
    p = HestonParams(kappa=1e-6, theta=0.04, sigma=1e-4, rho=0.0, v0=0.04)
    S = torch.tensor([90.0, 100.0, 110.0], dtype=torch.float64)
    tau = torch.full_like(S, 30 / 365)
    v = torch.full_like(S, 0.04)
    price, delta, _ = heston_call(S, v, tau, 100.0, p, n_nodes=512)
    ref = bs_price(S, 100.0, 0.2, tau)
    ref_d = bs_delta(S, 100.0, 0.2, tau)
    assert torch.allclose(price, ref, atol=2e-3), (price, ref)
    assert torch.allclose(delta, ref_d, atol=2e-3)


def test_mc_price_matches_characteristic_function():
    """The paper reports q = 1.69 for the ATM call under its Heston parameters."""
    torch.manual_seed(2)
    p = PAPER_HESTON
    price_cf, delta_cf, _ = heston_call(torch.tensor(100.0), torch.tensor(p.v0), torch.tensor(30 / 365), 100.0, p)
    paths = simulate_heston(p, 400_000, N_STEPS, DT, dtype=torch.float64)
    payoff = (paths["S"][:, -1] - 100.0).clamp_min(0.0)
    mc = payoff.mean().item()
    se = payoff.std().item() / math.sqrt(payoff.numel())
    assert abs(price_cf.item() - 1.69) < 0.03, price_cf
    assert abs(mc - price_cf.item()) < max(4 * se, 0.03), (mc, price_cf.item(), se)
