"""Checks for the November additions: Bates pricing and the minimum-variance delta."""
import torch

from deephedge.sim.heston import PAPER_HESTON as p
from deephedge.pricing.heston_cf import heston_call, bates_call
from deephedge.hedgers.classical import min_variance_delta, band_around

DT = 1.0 / 365.0


def test_bates_reduces_to_heston_without_jumps():
    S, v, tau = torch.tensor([90.0, 100.0, 105.0]), torch.tensor([0.04, 0.001, 0.2]), torch.tensor([30 * DT, 10 * DT, DT])
    h = heston_call(S, v, tau, 100.0, p)
    b = bates_call(S, v, tau, 100.0, p, 1e-12, -0.05, 0.05)
    for x, y in zip(h, b[:3]):
        assert (x - y).abs().max() < 1e-8


def test_bates_price_and_jump_term_at_the_money():
    price, d_s, d_v, jump_cov = bates_call(torch.tensor(100.0), torch.tensor(0.04), torch.tensor(30 * DT), 100.0, p, 5.0, -0.05, 0.05)
    assert abs(price.item() - 2.5667) < 2e-3          # agrees with 2.564 +- 0.002 from two million simulated paths
    assert 0.6 < d_s.item() < 0.72 and jump_cov.item() > 0


def test_minimum_variance_delta_at_inception():
    paths = {"S": torch.full((1, 31), 100.0), "V": torch.full((1, 31), 0.04)}
    mv = min_variance_delta(paths, p, DT, 100.0, n_nodes=512)[0, 0].item()
    _, u_s, u_v = heston_call(torch.tensor(100.0), torch.tensor(0.04), torch.tensor(30 * DT), 100.0, p)
    assert abs(mv - (u_s + p.rho * p.sigma * u_v / 100.0).item()) < 1e-6
    assert abs(mv - 0.298) < 2e-3 and abs(u_s.item() - 0.696) < 2e-3      # below the model delta: rho < 0
    mv_jump = min_variance_delta(paths, p, DT, 100.0, jumps=(5.0, -0.05, 0.05), n_nodes=256)[0, 0].item()
    assert abs(mv_jump - 0.351) < 3e-3


def test_band_holds_inside_and_moves_to_the_edge():
    target = torch.tensor([[0.5, 0.52, 0.7, 0.3]])
    pos = band_around(target, torch.full_like(target, 0.1))
    assert torch.allclose(pos, torch.tensor([[0.4, 0.42, 0.6, 0.4]]))
