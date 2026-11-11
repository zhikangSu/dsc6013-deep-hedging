"""How far do the real-data networks sit from the Black-Scholes delta, and in which direction?

    python scripts/diagnostics/btc_position_bias.py

For each saved Kumar-window model: mean signed and mean absolute deviation of the position from the BS
delta over all valid steps of the test episodes (and of the 2021 window models on the 2021 test days),
plus the mean P&L.  A hedge that is systematically longer or shorter than delta carries a directional
exposure: it earns when the market moves its way and loses when it does not.
"""
import glob, os, sys, json
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from deephedge.data.episodes_torch import load_episode_frames, frames_to_tensors, standardize_features
from deephedge.hedgers.shared import make_hedger, episode_pnl

def load(a, b):
    d = frames_to_tensors(load_episode_frames("data/episodes", a, b), max_rel_spread=0.5)
    d["xfeat"] = standardize_features(d["feat"]); return d

def stats(model, d):
    with torch.no_grad():
        pos = model(d["xfeat"], d["mask"], d["feat"][..., 3])
    ref, m = d["feat"][..., 3], d["mask"]
    dev = (pos - ref)[m]
    call = (d["feat"][..., 4] > 0.5)[m]
    pnl = episode_pnl(pos, d["S"], d["V"], d["mask"], 0.0005)[0]
    ret = (d["S"].gather(1, (m.sum(1) - 1).clamp_min(0).unsqueeze(1)).squeeze(1) / d["S"][:, 0] - 1)
    # P&L regressed on the day's underlying return (in USD per 1% move): a pure hedge has slope ~0
    x = ret * 100; slope = ((x - x.mean()) * (pnl - pnl.mean())).sum() / ((x - x.mean()) ** 2).sum()
    return {"signed": dev.mean().item(), "abs": dev.abs().mean().item(), "signed_calls": dev[call].mean().item(), "signed_puts": dev[~call].mean().item(),
            "mean_pnl": pnl.mean().item(), "pnl_per_1pct_move": slope.item()}

out = {}
for win, (a, b), folder, tags in (("kumar_test", ("2023-09-01", "2024-12-31"), "results/W6_btc_kumar", ["", "_pretrained", "_zeroshot"]),
                                  ("y2021_test", ("2021-10-01", "2021-12-31"), "results/W6_btc_prelim2", ["", "_pretrained", "_zeroshot"])):
    d = load(a, b)
    ref = d["feat"][..., 3]
    pnl0 = episode_pnl(torch.where(d["mask"], ref, torch.zeros_like(ref)), d["S"], d["V"], d["mask"], 0.0005)[0]
    print(f"\n{win}: {d['feat'].shape[0]} episodes; BS delta mean P&L {pnl0.mean():.1f}")
    for tag in tags:
        for kind in ("ffn_noprev", "ffn_prev", "band", "ffn_lb4", "lstm"):
            rows = []
            files = sorted(glob.glob(f"{folder}/{kind}{tag}_seed*.pt"))
            if not files and win == "kumar_test":      # look-back and LSTM runs live with the sensitivity results
                files = sorted(glob.glob(f"results/W8_btc_sensitivity/{kind}_arch{tag}_seed*.pt"))
            for f in files:
                m = make_hedger(kind, 5); m.load_state_dict(torch.load(f, map_location="cpu")); m.eval()
                rows.append(stats(m, d))
            if rows:
                avg = {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}
                out[f"{win}|{kind}{tag}"] = avg
                print(f"  {kind + tag:26s} position minus delta: mean {avg['signed']:+.3f} (calls {avg['signed_calls']:+.3f}, puts {avg['signed_puts']:+.3f}), mean |.| {avg['abs']:.3f};"
                      f" mean P&L {avg['mean_pnl']:7.1f}; P&L per +1% move {avg['pnl_per_1pct_move']:+.1f} USD")
os.makedirs("results/W8_btc_sensitivity", exist_ok=True)
json.dump(out, open("results/W8_btc_sensitivity/position_bias.json", "w"), indent=1)
