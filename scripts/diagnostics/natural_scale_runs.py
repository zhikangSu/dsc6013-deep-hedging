"""Train the paper's experiments with the variance swap in its natural unit (no x1000 quoting) and the
paper's stated setup (batch 256, Adam, learning rate 0.005, no decay) for 200,000 steps, the only iteration
count the paper mentions (Section 5.4).  Every 2,500 steps the current weights are priced on 200,000 fixed
validation paths (scripts/diagnostics/exp4_constant_lr.py), so each checkpoint can be compared with all the
numbers the paper reports for that experiment.

    python scripts/diagnostics/natural_scale_runs.py            # 10 runs in parallel, about an hour on a laptop
    python scripts/diagnostics/natural_scale_summary.py
"""
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "W11_natural_scale")
PY = os.path.join(ROOT, ".venv", "bin", "python")
COMMON = ["--config", "experiments/diag_heston_natural.yaml", "--batch", "256", "--const_iters", "200000", "--decay_iters", "0",
          "--eval_every", "2500", "--n_val", "200000", "--threads", "1"]
RUNS = [("exp1", ["--loss", "cvar", "--alpha", "0.5", "--cost", "0", "--use_prev", "true"], (0, 1)),
        ("exp3", ["--loss", "cvar", "--alpha", "0.99", "--cost", "0", "--use_prev", "true"], (0, 1)),
        ("exp4_prev", ["--loss", "cvar", "--alpha", "0.99", "--cost", "0.01", "--use_prev", "true"], (0, 1)),
        ("exp4_noprev", ["--loss", "cvar", "--alpha", "0.99", "--cost", "0.01", "--use_prev", "false"], (0, 1)),
        ("exp5h_c64", ["--loss", "entropic", "--lam", "1.0", "--cost", "0.015625", "--use_prev", "true"], (0,)),
        ("exp5h_c1024", ["--loss", "entropic", "--lam", "1.0", "--cost", "0.0009765625", "--use_prev", "true"], (0,))]


def run(job):
    name, args, seed = job
    out = os.path.join(OUT, f"{name}_seed{seed}.json")
    if os.path.exists(out):
        return name, seed, "exists"
    with open(os.path.join(OUT, f"{name}_seed{seed}.log"), "w") as log:
        r = subprocess.run([PY, "scripts/diagnostics/exp4_constant_lr.py", *COMMON, *args, "--seed", str(seed), "--out", out],
                           cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": ROOT, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    return name, seed, r.returncode


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = [(n, a, s) for n, a, seeds in RUNS for s in seeds]
    with ThreadPoolExecutor(max_workers=int(sys.argv[1]) if len(sys.argv) > 1 else 10) as ex:
        for res in ex.map(run, jobs):
            print(*res, flush=True)
