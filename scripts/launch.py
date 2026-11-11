"""Run a list of shell commands in parallel across GPUs.

    python scripts/launch.py jobs.txt --gpus 4,5,6,7 --per-gpu 6

Each line of jobs.txt is one command; the launcher prepends CUDA_VISIBLE_DEVICES and appends
`--device cuda:0`.  Finished jobs are recorded in jobs.txt.done so a re-run skips them.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from queue import Queue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--per-gpu", type=int, default=4)
    args = ap.parse_args()
    gpus = args.gpus.split(",")
    done_path = args.jobs + ".done"
    done = set()
    if os.path.exists(done_path):
        done = set(l.strip() for l in open(done_path) if l.strip())
    jobs = [l.strip() for l in open(args.jobs) if l.strip() and not l.startswith("#") and l.strip() not in done]
    print(f"{len(jobs)} jobs to run on gpus {gpus} ({args.per_gpu} per gpu)", flush=True)
    q: Queue = Queue()
    for j in jobs:
        q.put(j)
    lock = threading.Lock()
    failures = []

    def worker(gpu: str, slot: int):
        while True:
            try:
                cmd = q.get_nowait()
            except Exception:
                return
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
            full = f"{cmd} --device cuda:0"
            if full.startswith("python "):
                full = sys.executable + full[len("python"):]
            t0 = time.time()
            r = subprocess.run(full, shell=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            dt = time.time() - t0
            with lock:
                if r.returncode == 0:
                    with open(done_path, "a") as f:
                        f.write(cmd + "\n")
                    print(f"[gpu{gpu}/{slot}] ok {dt:5.0f}s  {cmd[-90:]}", flush=True)
                else:
                    failures.append(cmd)
                    print(f"[gpu{gpu}/{slot}] FAIL {dt:5.0f}s {cmd}\n{r.stdout[-2000:]}", flush=True)
            q.task_done()

    threads = []
    for g in gpus:
        for s in range(args.per_gpu):
            t = threading.Thread(target=worker, args=(g, s), daemon=True)
            t.start()
            threads.append(t)
            time.sleep(0.5)
    for t in threads:
        t.join()
    print(f"finished; {len(failures)} failures", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
