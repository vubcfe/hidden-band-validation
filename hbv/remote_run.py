"""Run round-4 jobs (PREREG_PILOT v4) on one GPU host: several seeds in parallel.

  python remote_run.py --hide B08 --seeds 0,1,2 [--data /path/hb_data.h5 | --hf-repo <user>/<dataset>]
                       [--out ./hb_out] [--iters 100000] [--push]

* Data: local hb_data.h5, or downloaded from the Hugging Face dataset repo (HF_TOKEN if private).
* Training: one process per seed on the same GPU (data held on the GPU); resumes from <run>/last.pt.
* Reference-free features are computed once (seed independent) while the networks train.
* --push uploads checkpoints, logs and CSVs to <hf-repo>/results/<hide>/ (HF_TOKEN with write access).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def ensure(pkgs):
    import importlib.util
    miss = [p for p in pkgs if importlib.util.find_spec(p) is None]
    if miss:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *miss])


def push(api, repo, files, dest):
    for f in files:
        if Path(f).exists():
            api.upload_file(path_or_fileobj=str(f), path_in_repo=f"{dest}/{Path(f).name}", repo_id=repo,
                            repo_type="dataset")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hide", default="B08")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--iters", type=int, default=100_000)
    ap.add_argument("--data")
    ap.add_argument("--hf-repo", default=None)
    ap.add_argument("--out", default="hb_out")
    ap.add_argument("--push", action="store_true")
    ap.add_argument("--arch", default="dsen2")
    a = ap.parse_args()
    ensure(["h5py", "scipy", "huggingface_hub"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = a.data
    if not data:
        from huggingface_hub import hf_hub_download
        data = hf_hub_download(a.hf_repo, "hb_data.h5", repo_type="dataset", token=os.environ.get("HF_TOKEN"),
                               local_dir=str(out / "data"))
    hb = str(HERE / "hb.py")
    py = sys.executable
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    seeds = [int(s) for s in a.seeds.split(",")]
    cache = out / "cache"
    # fill the training patches once before the parallel seeds start
    subprocess.check_call([py, "-c", f"import sys; sys.path.insert(0, {str(HERE)!r}); import hb; "
                                     f"from pathlib import Path; hb.prep_train({data!r}, Path({str(cache)!r}))"])
    import torch
    n_gpu = torch.cuda.device_count()                    
    print(f"GPUs visible: {n_gpu}", flush=True)
    procs = {}
    for k, s in enumerate(seeds):
        run = out / f"run_{a.hide}{'' if a.arch == 'dsen2' else '_' + a.arch}_s{s}"
        if not (run / "DONE").exists():
            run.mkdir(parents=True, exist_ok=True)
            env_s = dict(env, CUDA_VISIBLE_DEVICES=str(k % n_gpu)) if n_gpu > 1 else env   # round-robin seeds
            procs[s] = subprocess.Popen([py, hb, "train", data, str(run), "--hide", a.hide, "--seed", str(s),
                                         "--iters", str(a.iters), "--cache", str(cache), "--arch", a.arch], env=env_s,
                                        stdout=open(run / "stdout.txt", "a"), stderr=subprocess.STDOUT)
    feat = out / f"features_{a.hide}.csv"
    if not feat.exists():
        subprocess.check_call([py, hb, "features", data, str(feat), "--hide", a.hide],
                              env=dict(os.environ, OMP_NUM_THREADS="2"))
    api = None
    if a.push:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ["HF_TOKEN"])
        push(api, a.hf_repo, [feat], f"results/{a.hide}")
    for s, p in procs.items():
        rc = p.wait()
        print(f"seed {s}: train exit {rc}", flush=True)
    for s in seeds:
        run = out / f"run_{a.hide}{'' if a.arch == 'dsen2' else '_' + a.arch}_s{s}"
        csv = out / f"eval_{a.hide}{'' if a.arch == 'dsen2' else '_' + a.arch}_s{s}.csv"
        if (run / "DONE").exists() and not csv.exists():
            subprocess.check_call([py, hb, "eval", data, str(run / "last.pt"), str(csv), "--hide", a.hide])
        if api:
            push(api, a.hf_repo, [run / "last.pt", run / "step20000.pt", run / "log.txt", csv],
                 f"results/{a.hide}{'' if a.arch == 'dsen2' else '_' + a.arch}/s{s}")
    print("FINISHED", time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)


if __name__ == "__main__":
    main()
