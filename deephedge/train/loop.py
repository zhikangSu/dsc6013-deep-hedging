"""Training and evaluation of deep hedging policies on simulated worlds."""
from __future__ import annotations

import math
import time

import torch
from torch import nn

from deephedge.sim.heston import HestonParams, simulate_heston, simulate_gbm
from deephedge.sim.bates import BatesParams, simulate_bates
from deephedge.instruments.variance_swap import variance_swap_path
from deephedge.instruments.payoffs import call_payoff, put_payoff, call_spread_payoff
from deephedge.hedgers.deep import DeepHedger, pnl_from_deltas
from deephedge.hedgers.ntb import NTBHedger
from deephedge.hedgers.classical import heston_model_hedge, bs_delta_hedge, min_variance_delta
from deephedge.pricing.bs import bs_delta
from deephedge.risk.measures import cvar_oce, entropic, quadratic
from deephedge.eval.metrics import summarize_pnl, risk_value


class World:
    """A simulated market: paths, hedging-instrument prices, policy features and the liability Z."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.model = cfg.get("model", "heston")
        self.n_steps = int(cfg.get("n_steps", 30))
        self.dt = float(cfg.get("dt", 1.0 / 365.0))
        self.K = float(cfg.get("K", 100.0))
        self.payoff_name = cfg.get("payoff", "call")
        self.instruments = list(cfg.get("instruments", ["stock", "varswap"]))
        self.d = len(self.instruments)
        self.int_rule = cfg.get("int_rule", "left")
        # The variance swap is quoted in variance units (~0.003), so model positions in it are
        # O(300).  Quoting it in scaled units leaves P&L and proportional costs unchanged
        # (position/scale x price*scale) but keeps the network outputs O(1).
        self.varswap_scale = float(cfg.get("varswap_scale", 1.0))
        # discrete=True prices the swap with the left-point sum the simulator uses, so it is an exact martingale
        # on the grid; False uses the paper's continuous-time formula (30)-(31) as printed (ablation).
        self.varswap_discrete = bool(cfg.get("varswap_discrete", True))
        # reference delta of the band network: "bs" (instantaneous-vol Black-Scholes) or "mv" (minimum variance)
        self.ntb_ref = cfg.get("ntb_ref", "bs")
        # Paper Section 5.4: n_assets independent Heston markets hedged jointly (instruments are
        # ordered stock_1..stock_A, then varswap_1..varswap_A; the liability is the sum of ATM calls).
        self.n_assets = int(cfg.get("n_assets", 1))
        if self.n_assets > 1 and self.model != "heston":
            raise ValueError("n_assets > 1 is only implemented for the heston world")
        self.d = len(self.instruments) * self.n_assets
        if self.model == "heston":
            self.p = HestonParams(**cfg.get("heston", {}))
            self.n_features = 2 * self.n_assets
        elif self.model == "bates":
            self.pb = BatesParams(**cfg.get("bates", {}))
            self.p = self.pb.heston
            self.n_features = 2
            if "varswap" in self.instruments:
                raise ValueError("variance swap pricing is only implemented for the pure heston world")
        elif self.model == "gbm":
            self.sigma = float(cfg.get("sigma", 0.2))
            self.s0 = float(cfg.get("s0", 100.0))
            self.n_features = 1
            if "varswap" in self.instruments:
                raise ValueError("variance swap needs the heston world")
        else:
            raise ValueError(self.model)

    def payoff(self, S_T: torch.Tensor) -> torch.Tensor:
        if self.payoff_name == "call":
            return call_payoff(S_T, self.K)
        if self.payoff_name == "put":
            return put_payoff(S_T, self.K)
        if self.payoff_name == "call_spread":
            return call_spread_payoff(S_T, self.K, float(self.cfg.get("K2", self.K + 1.0)))
        raise ValueError(self.payoff_name)

    @torch.no_grad()
    def sample(self, n: int, device, dtype=torch.float32):
        if self.model == "heston" and self.n_assets > 1:
            sets = [simulate_heston(self.p, n, self.n_steps, self.dt, device, dtype, self.int_rule) for _ in range(self.n_assets)]
            S = torch.stack([s["S"] for s in sets], dim=-1)          # [N, n+1, A]
            V = torch.stack([s["V"] for s in sets], dim=-1)
            paths = {"S": S, "V": V, "per_asset": sets}
            feats = torch.cat([torch.log(S[:, :-1]), V[:, :-1]], dim=-1)   # [N, n, 2A]
            prices = [S[..., h] for h in range(self.n_assets)]
            if "varswap" in self.instruments:
                prices += [variance_swap_path(s, self.p, self.dt, discrete=self.varswap_discrete) * self.varswap_scale for s in sets]
            prices = torch.stack(prices, dim=-1)
            Z = sum(self.payoff(S[:, -1, h]) for h in range(self.n_assets))
            return paths, feats, prices, Z
        if self.model == "heston":
            paths = simulate_heston(self.p, n, self.n_steps, self.dt, device, dtype, self.int_rule)
            feats = torch.stack([torch.log(paths["S"][:, :-1]), paths["V"][:, :-1]], dim=-1)
        elif self.model == "bates":
            paths = simulate_bates(self.pb, n, self.n_steps, self.dt, device, dtype)
            feats = torch.stack([torch.log(paths["S"][:, :-1]), paths["V"][:, :-1]], dim=-1)
        else:
            paths = simulate_gbm(self.s0, self.sigma, n, self.n_steps, self.dt, device, dtype)
            feats = torch.log(paths["S"][:, :-1]).unsqueeze(-1)
        prices = [paths["S"]]
        if "varswap" in self.instruments:
            prices.append(variance_swap_path(paths, self.p, self.dt, discrete=self.varswap_discrete) * self.varswap_scale)
        prices = torch.stack(prices, dim=-1)
        Z = self.payoff(paths["S"][:, -1])
        return paths, feats, prices, Z

    @torch.no_grad()
    def ref_delta(self, paths: dict) -> torch.Tensor:
        """Reference delta of the band network, [N, n_steps]: Black-Scholes with the instantaneous vol, or
        the minimum-variance delta when world.ntb_ref == "mv"."""
        if self.ntb_ref == "mv":
            jumps = (self.pb.lam, self.pb.mu_j, self.pb.sig_j) if self.model == "bates" else None
            return min_variance_delta(paths, self.p, self.dt, self.K, jumps=jumps, n_nodes=int(self.cfg.get("ntb_ref_nodes", 256)))
        S, V = paths["S"][:, :-1], paths["V"][:, :-1]
        N, n = S.shape
        k = torch.arange(n, device=S.device, dtype=torch.float64).unsqueeze(0).expand(N, -1)
        tau = (n - k) * self.dt
        sig = V.double().clamp_min(1e-8).sqrt()
        return bs_delta(S.double(), self.K, sig, tau).to(S.dtype)

    def baseline_deltas(self, name: str, paths: dict) -> torch.Tensor:
        if self.n_assets > 1:
            per_inst = len(self.instruments)
            stocks, swaps = [], []
            for s in paths["per_asset"]:
                if name == "heston_model":
                    d_h, _ = heston_model_hedge(s, self.p, self.dt, self.K, d=per_inst)
                    if per_inst == 2:
                        d_h[..., 1] = d_h[..., 1] / self.varswap_scale
                elif name == "bs_delta":
                    d_h = bs_delta_hedge(s, self.dt, self.K, sigma=None, d=per_inst)
                elif name == "no_hedge":
                    d_h = torch.zeros(s["S"].shape[0], self.n_steps, per_inst, device=s["S"].device, dtype=s["S"].dtype)
                else:
                    raise ValueError(name)
                stocks.append(d_h[..., 0])
                if per_inst == 2:
                    swaps.append(d_h[..., 1])
            return torch.stack(stocks + swaps, dim=-1)
        K2 = float(self.cfg.get("K2", self.K + 1.0)) if self.payoff_name == "call_spread" else None
        if name == "heston_model":
            deltas, _ = heston_model_hedge(paths, self.p, self.dt, self.K, d=self.d, K2=K2)
            if self.d == 2:
                deltas[..., 1] = deltas[..., 1] / self.varswap_scale
            return deltas
        if name == "bs_delta":
            sigma = None if self.model in ("heston", "bates") else self.sigma
            deltas = bs_delta_hedge(paths, self.dt, self.K, sigma=sigma, d=self.d)
            if K2 is not None:
                deltas = deltas - bs_delta_hedge(paths, self.dt, K2, sigma=sigma, d=self.d)
            return deltas
        if name == "no_hedge":
            return torch.zeros(paths["S"].shape[0], self.n_steps, self.d, device=paths["S"].device, dtype=paths["S"].dtype)
        raise ValueError(name)


class Objective:
    def __init__(self, loss_cfg: dict, device):
        self.cfg = loss_cfg
        self.type = loss_cfg["type"]
        self.params = []
        if self.type == "cvar":
            self.w = nn.Parameter(torch.zeros((), device=device))
            self.params = [self.w]

    def __call__(self, pnl: torch.Tensor) -> torch.Tensor:
        if self.type == "cvar":
            return cvar_oce(pnl, float(self.cfg["alpha"]), self.w)
        if self.type == "entropic":
            return entropic(pnl, float(self.cfg["lam"]))
        if self.type == "quadratic":
            return quadratic(pnl, float(self.cfg.get("p0", 0.0)))
        raise ValueError(self.type)


def build_model(cfg: dict, world: World, device):
    m = cfg.get("model", {})
    if m.get("type", "deep") == "ntb":
        return NTBHedger(world.n_steps, world.d, world.n_features, hidden=m.get("hidden")).to(device)
    return DeepHedger(world.n_steps, world.d, world.n_features, hidden=m.get("hidden"), use_prev=bool(m.get("use_prev", True))).to(device)


def policy_deltas(model, world: World, paths, feats, prices):
    if isinstance(model, NTBHedger):
        return model(feats, prices, delta_ref=world.ref_delta(paths))
    return model(feats, prices)


@torch.no_grad()
def recalibrate_bn(model, world: World, device, n_batches: int = 200, batch: int = 4096, seed: int = 0):
    """Re-estimate the batch-norm running statistics with cumulative averages over many fresh
    batches.  During training the running statistics lag the fast-moving weights and, with the
    heavy-tailed variance feature, differ noticeably from the batch statistics the policy was
    optimised with; this makes the eval-mode policy match the train-mode policy."""
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bns:
        return
    saved = [(m.momentum, m.num_batches_tracked.clone()) for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None  # cumulative moving average
    model.train()
    torch.manual_seed(seed + 30_000)
    for _ in range(n_batches):
        paths, feats, prices = world.sample(batch, device)[:3]
        policy_deltas(model, world, paths, feats, prices)
    for m, (mom, _) in zip(bns, saved):
        m.momentum = mom
    model.eval()


def train(cfg: dict, device, seed: int, log=print):
    torch.manual_seed(seed)
    world = World(cfg["world"])
    tr = cfg.get("train", {})
    batch = int(tr.get("batch_size", 4096))
    n_iter = int(tr.get("n_iter", 5000))
    lr = float(tr.get("lr", 0.005))
    lr_final = float(tr.get("lr_final", lr / 10))
    eval_every = int(tr.get("eval_every", 500))
    n_val = int(tr.get("n_val", 50000))
    cost_eps = float(cfg.get("cost_eps", 0.0))
    objective = Objective(cfg["loss"], device)
    model = build_model(cfg, world, device)
    opt = torch.optim.Adam(list(model.parameters()) + objective.params, lr=lr)
    # constant learning rate (as in the paper) for the first part, then exponential decay to lr_final
    n_const = int(float(tr.get("const_frac", 0.6)) * n_iter)
    ratio = lr_final / lr

    def lr_factor(it: int) -> float:
        if it <= n_const or n_iter <= n_const:
            return 1.0
        return ratio ** ((it - n_const) / (n_iter - n_const))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)

    torch.manual_seed(seed + 10_000)
    vpaths, vf, vp, vz = world.sample(n_val, device)
    torch.manual_seed(seed + 1)
    history = []
    t0 = time.time()
    model.train()
    for it in range(1, n_iter + 1):
        paths, feats, prices, Z = world.sample(batch, device)
        deltas = policy_deltas(model, world, paths, feats, prices)
        pnl, _, _, _ = pnl_from_deltas(deltas, prices, Z, cost_eps)
        loss = objective(pnl)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        sched.step()
        if it % eval_every == 0 or it == n_iter:
            model.eval()
            with torch.no_grad():
                vd = policy_deltas(model, world, vpaths, vf, vp)
                vpnl, vcost, _, _ = pnl_from_deltas(vd, vp, vz, cost_eps)
                val_risk = risk_value(vpnl, cfg["loss"])
            model.train()
            rec = {"iter": it, "train_loss": loss.item(), "val_risk": val_risk, "val_mean_pnl": vpnl.mean().item(),
                   "val_mean_cost": vcost.mean().item(), "lr": sched.get_last_lr()[0], "time": time.time() - t0}
            history.append(rec)
            log(f"it {it:6d} loss {loss.item():.4f} val_risk {val_risk:.4f} mean_pnl {rec['val_mean_pnl']:.4f} "
                f"cost {rec['val_mean_cost']:.4f} lr {rec['lr']:.5f} t {rec['time']:.0f}s")
    if int(tr.get("bn_recalib_batches", 200)) > 0:
        # keep the as-trained running statistics so that both evaluation modes can be compared later
        model.pre_recal_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        recalibrate_bn(model, world, device, n_batches=int(tr.get("bn_recalib_batches", 200)), batch=batch, seed=seed)
        with torch.no_grad():
            vd = policy_deltas(model, world, vpaths, vf, vp)
            vpnl, vcost, _, _ = pnl_from_deltas(vd, vp, vz, cost_eps)
            val_risk = risk_value(vpnl, cfg["loss"])
        history.append({"iter": n_iter, "train_loss": float("nan"), "val_risk": val_risk, "val_mean_pnl": vpnl.mean().item(),
                        "val_mean_cost": vcost.mean().item(), "lr": 0.0, "time": time.time() - t0, "bn_recalibrated": True})
        log(f"after BN recalibration: val_risk {val_risk:.4f} mean_pnl {vpnl.mean().item():.4f} cost {vcost.mean().item():.4f}")
    model.eval()
    return model, world, objective, history


@torch.no_grad()
def evaluate(model, world: World, cfg: dict, device, seed: int, n_test: int, baselines=(), chunk: int = 50000,
             keep_paths: int = 0):
    """Evaluate the policy and rule-based baselines on the same fresh test paths."""
    torch.manual_seed(seed + 20_000)
    cost_eps = float(cfg.get("cost_eps", 0.0))
    names = ["deep"] + list(baselines)
    pnls = {n: [] for n in names}
    costs = {n: [] for n in names}
    turns = {n: [] for n in names}
    ntr = {n: [] for n in names}
    sample = None
    done = 0
    while done < n_test:
        n = min(chunk, n_test - done)
        paths, feats, prices, Z = world.sample(n, device)
        deltas = {"deep": policy_deltas(model, world, paths, feats, prices)}
        for b in baselines:
            deltas[b] = world.baseline_deltas(b, paths)
        for name, dl in deltas.items():
            pnl, cost, turnover, n_trades = pnl_from_deltas(dl, prices, Z, cost_eps)
            pnls[name].append(pnl.cpu()); costs[name].append(cost.cpu()); turns[name].append(turnover.cpu()); ntr[name].append(n_trades.cpu())
        if sample is None and keep_paths > 0:
            k = min(keep_paths, n)
            sample = {"S": paths["S"][:k].cpu(), "V": paths["V"][:k].cpu(), "prices": prices[:k].cpu(), "Z": Z[:k].cpu(),
                      "deltas": {name: dl[:k].cpu() for name, dl in deltas.items()}}
        done += n
    metrics = {}
    raw = {}
    for name in names:
        p = torch.cat(pnls[name]); c = torch.cat(costs[name]); t = torch.cat(turns[name]); nt = torch.cat(ntr[name])
        m = summarize_pnl(p, c, t, nt)
        m["price"] = risk_value(p, cfg["loss"])
        metrics[name] = m
        raw[name] = p
    return metrics, raw, sample
