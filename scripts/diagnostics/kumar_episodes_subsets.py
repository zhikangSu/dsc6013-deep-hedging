"""Where do the simulation-pretrained networks lose against the delta hedge on the episodes built without
entry filters (scripts/build_episodes_kumar.py)?

The test episodes are split by the contract's state at the first step:
    inside   moneyness 0.5-2 and maturity 1-180 days (the entry filters of the main results)
    outside  everything else (maturities above 180 days or below 1 day, extreme moneyness)
The pretraining simulator draws maturities of 1.5-120 days and moneyness 0.6-1.8, so "outside" is also outside
what the networks saw.  CVaR 95% of each subset is computed on that subset alone (paired day-clustered bootstrap).

    python scripts/diagnostics/kumar_episodes_subsets.py > results/W10_btc_checks/kumar_episodes/subsets.txt
    (also writes subsets.json next to it)
"""
from __future__ import annotations

import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from btc_train import eval_model, paired_cluster_ci, rule_positions                      # noqa: E402
from deephedge.data.episodes_torch import load_episode_frames, frames_to_tensors, standardize_features   # noqa: E402
from deephedge.hedgers.shared import make_hedger, episode_pnl                              # noqa: E402

EP, OUT = "data/episodes_nofilter", "results/W10_btc_checks/kumar_episodes"
SPLITS = {"test": ("2023-09-01", "2024-12-31"), "ext": ("2025-01-01", "2026-12-31")}
KINDS = ["ffn_noprev", "ffn_prev", "ffn_lb4", "lstm", "band"]
# tag of the saved weights, cost per trade, liquidation charged
SETS = {"our cost": ({"ffn_noprev": "_zeroshot", "ffn_prev": "_zeroshot", "band": "_zeroshot", "ffn_lb4": "_arch_zeroshot", "lstm": "_arch_zeroshot"}, 0.0005, True),
        "Kumar's cost": ({k: "_kc_zeroshot" for k in KINDS}, 0.00025, False)}


def main():
    torch.set_num_threads(4)
    res = {}
    for split, (a, b) in SPLITS.items():
        d = frames_to_tensors(load_episode_frames(EP, a, b), device="cpu", value_col="option_value_usd", max_rel_spread=0.5, spread_mode="drop")
        d["xfeat"] = standardize_features(d["feat"])
        m0, ttm0 = d["feat"][:, 0, 0], d["feat"][:, 0, 1] * 365.0
        inside = (m0 >= 0.5) & (m0 <= 2.0) & (ttm0 >= 1.0) & (ttm0 <= 180.0)
        subsets = {"all": torch.ones_like(inside), "inside": inside, "outside": ~inside,
                   "outside: maturity > 180 d": ttm0 > 180.0, "outside: maturity < 1 d": ttm0 < 1.0,
                   "outside: moneyness": ((m0 < 0.5) | (m0 > 2.0)) & (ttm0 >= 1.0) & (ttm0 <= 180.0)}
        print(f"== {split}: {inside.numel()} episodes over {len(d['days'])} days; inside {int(inside.sum())}, outside {int((~inside).sum())}")
        res[split] = {}
        for label, (tags, cost, liq) in SETS.items():
            delta = episode_pnl(rule_positions("bs_delta", d["feat"], d["S"], cost, mask=d["mask"]), d["S"], d["V"], d["mask"], cost, liquidate=liq)[0]
            print(f"-- {label}")
            res[split][label] = {}
            for kind in KINDS:
                model = make_hedger(kind, d["feat"].shape[-1])
                model.load_state_dict(torch.load(os.path.join(OUT, f"{kind}{tags[kind]}_seed0.pt"), map_location="cpu")); model.eval()
                pnl = eval_model(model, d, cost, liquidate=liq)[0]
                parts = []
                for name, sel in subsets.items():
                    if int(sel.sum()) < 200:
                        parts.append(f"{name}: n={int(sel.sum())}"); continue
                    r = paired_cluster_ci([pnl[sel]], [delta[sel]], d["day_idx"][sel], n_boot=500)
                    parts.append(f"{name} (n={int(sel.sum())}, delta {r['cvar95_b']:.0f}): {r['rel_diff_pct']:+.1f}% [{100*r['diff_ci'][0]/r['cvar95_b']:+.1f}, {100*r['diff_ci'][1]/r['cvar95_b']:+.1f}]")
                    res[split][label].setdefault(kind, {})[name] = {"n": int(sel.sum()), "delta_cvar": round(r["cvar95_b"], 1), "pct": round(r["rel_diff_pct"], 1),
                                                                      "lo": round(100 * r["diff_ci"][0] / r["cvar95_b"], 1), "hi": round(100 * r["diff_ci"][1] / r["cvar95_b"], 1)}
                print(f"{kind:11s} " + " | ".join(parts), flush=True)
    with open(os.path.join(OUT, "subsets.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
