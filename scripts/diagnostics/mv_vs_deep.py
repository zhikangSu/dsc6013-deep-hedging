"""Read-only diagnostic: trained deep hedgers vs minimum-variance-delta rules on the SAME test paths
(stock-only Heston benchmark, CVaR 0.95).  Rules are tuned on a separate validation block."""
import sys, os, glob, time, yaml, torch
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from deephedge.train.loop import World, build_model
from deephedge.pricing.heston_cf import heston_call
from deephedge.hedgers.classical import bs_delta_hedge, whalley_wilmott_hedge, time_based_hedge
from deephedge.hedgers.deep import pnl_from_deltas

def cvar(loss, a=0.95):
    k = max(1, int(round((1 - a) * loss.numel())))
    return loss.sort(descending=True).values[:k].mean().item()

base = f"{REPO}/results/W4_I1_diagnosis"
cfg0 = yaml.safe_load(open(f"{base}/cost_0/prev_true/seed0/config.yaml"))
world = World(cfg0["world"])
torch.manual_seed(77)
NV, NT = 40_000, 80_000
paths, feats, prices, Z = world.sample(NV + NT, "cpu")
S, V = paths["S"], paths["V"]
n = world.n_steps
t0 = time.time()
k = torch.arange(n, dtype=torch.float64).unsqueeze(0).expand(S.shape[0], -1)
_, d_s, d_v = heston_call(S[:, :-1].double(), V[:, :-1].double(), (n - k) * world.dt, world.K, world.p, n_nodes=1024)
mv = (d_s + world.p.rho * world.p.sigma * d_v / S[:, :-1].double()).to(S.dtype)
bs = bs_delta_hedge(paths, world.dt, world.K, d=1)[..., 0]
print(f"pricing {time.time()-t0:.0f}s", flush=True)
va, te = slice(0, NV), slice(NV, NV + NT)
sub = lambda sl: {"S": S[sl], "V": V[sl]}
def loss_of(delta, sl, eps):
    pnl, cost, _, ntr = pnl_from_deltas(delta.unsqueeze(-1) if delta.dim() == 2 else delta, prices[sl], Z[sl], eps)
    return -pnl, cost.mean().item(), ntr.mean().item()
GRID = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 1e4, 1e5]
OLD = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]
def tuned_band(target, eps, grid):
    if eps == 0:
        l, c, t = loss_of(target[te], te, eps); return cvar(l), None, l
    best = min(grid, key=lambda lam: cvar(loss_of(whalley_wilmott_hedge(sub(va), world.dt, world.K, eps, lam, target=target[va])[..., 0], va, eps)[0]))
    l, c, t = loss_of(whalley_wilmott_hedge(sub(te), world.dt, world.K, eps, best, target=target[te])[..., 0], te, eps)
    return cvar(l), best, l
print("cost | BS daily | WW@BS old grid (lam) | WW@BS wide grid (lam) | MV daily | WW@MV wide (lam) | deep noprev | deep prev | deep_prev vs best-MV rule: diff [95% CI], paired bootstrap")
for eps in (0.0, 0.0005, 0.001, 0.002, 0.005, 0.01):
    l_bs = cvar(loss_of(bs[te], te, eps)[0])
    ww_old, lam_old, _ = tuned_band(bs, eps, OLD)
    ww_new, lam_new, _ = tuned_band(bs, eps, GRID)
    l_mv_daily = loss_of(mv[te], te, eps)[0]
    ww_mv, lam_mv, l_wwmv = tuned_band(mv, eps, GRID)
    best_rule_loss = l_wwmv if ww_mv <= cvar(l_mv_daily) else l_mv_daily
    deep = {}
    deep_loss0 = None
    for tag in ("prev_false", "prev_true"):
        vals = []
        for rd in sorted(glob.glob(f"{base}/cost_{eps:g}/{tag}/seed*")) or sorted(glob.glob(f"{base}/cost_{eps}/{tag}/seed*")):
            cfg = yaml.safe_load(open(f"{rd}/config.yaml"))
            m = build_model(cfg, world, "cpu"); m.load_state_dict(torch.load(f"{rd}/model.pt", map_location="cpu")); m.eval()
            with torch.no_grad():
                dl = m(feats[te], prices[te])
            l, c, t = loss_of(dl, te, eps)
            vals.append(cvar(l))
            if tag == "prev_true" and deep_loss0 is None: deep_loss0 = l
        deep[tag] = (sum(vals) / len(vals), len(vals)) if vals else (float("nan"), 0)
    g = torch.Generator().manual_seed(1)
    diffs = []
    for _ in range(300):
        idx = torch.randint(0, NT, (NT,), generator=g)
        diffs.append(cvar(deep_loss0[idx]) - cvar(best_rule_loss[idx]))
    diffs = torch.tensor(diffs)
    d0 = cvar(deep_loss0) - cvar(best_rule_loss)
    print(f"{eps:<6} | {l_bs:.3f} | {ww_old:.3f} ({lam_old}) | {ww_new:.3f} ({lam_new}) | {cvar(l_mv_daily):.3f} | {ww_mv:.3f} ({lam_mv}) | {deep['prev_false'][0]:.3f} | {deep['prev_true'][0]:.3f} (n={deep['prev_true'][1]}) | {d0:+.3f} [{diffs.quantile(0.025):+.3f}, {diffs.quantile(0.975):+.3f}]", flush=True)
