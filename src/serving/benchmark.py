import argparse
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

from src.data_pipeline import RAW_FEATURES, TARGET, load_data, temporal_split

ART = Path("artifacts")
REPORTS = Path("reports")


def pct(lat_ms):
    a = np.asarray(lat_ms)
    return {"n": int(a.size), "mean_ms": float(a.mean()),
            "p50_ms": float(np.percentile(a, 50)),
            "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)),
            "max_ms": float(a.max())}


def make_payloads(test, n, seed=42):
    """Real test rows, sampled with replacement, as API payloads."""
    rng = np.random.default_rng(seed)
    rows = test.iloc[rng.integers(0, len(test), n)]
    out = []
    for _, r in rows.iterrows():
        d = {"txn_id": str(r["txn_id"])}
        d.update({c: float(r[c]) for c in RAW_FEATURES})
        out.append(d)
    return out


def hardware_info():
    import os
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "cpu_count": os.cpu_count()}
    try:
        mem_kb = int(open("/proc/meminfo").readline().split()[1])
        info["ram_gb"] = round(mem_kb / 1024 / 1024, 1)
    except Exception:
        pass
    return info


# ---- A: model-only, in-process ----
def bench_model_only(test, n):
    pre = joblib.load(ART / "preprocessor.joblib")
    model = joblib.load(ART / "model.joblib")
    model.set_params(n_jobs=1)
    rows = [test[RAW_FEATURES].iloc[[i]] for i in
            np.random.default_rng(1).integers(0, len(test), n)]
    for r in rows[:100]:                                   # warm-up
        model.predict_proba(pre.transform(r))
    lat = []
    for r in rows:
        t = time.perf_counter()
        model.predict_proba(pre.transform(r))
        lat.append((time.perf_counter() - t) * 1000)
    return pct(lat)


# ---- B: HTTP sequential ----
def bench_http_sequential(url, payloads, warmup):
    s = requests.Session()                                 # keep-alive, like a real client
    for p in payloads[:warmup]:
        s.post(url, json=p).raise_for_status()
    lat, modes = [], {}
    t_start = time.perf_counter()
    for p in payloads[warmup:]:
        t = time.perf_counter()
        r = s.post(url, json=p)
        lat.append((time.perf_counter() - t) * 1000)
        r.raise_for_status()
        m = r.json()["mode"]
        modes[m] = modes.get(m, 0) + 1
    wall = time.perf_counter() - t_start
    res = pct(lat)
    res.update({"throughput_rps": len(lat) / wall, "modes": modes})
    return res, lat


# ---- C: HTTP concurrent ----
def bench_http_concurrent(url, payloads, workers, warmup):
    def one(p):
        s = getattr(one, "s", None)
        t = time.perf_counter()
        r = requests.post(url, json=p)
        ms = (time.perf_counter() - t) * 1000
        return ms, r.status_code
    with ThreadPoolExecutor(workers) as ex:               # warm-up
        list(ex.map(one, payloads[:warmup]))
    t_start = time.perf_counter()
    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(one, payloads[warmup:]))
    wall = time.perf_counter() - t_start
    lat = [o[0] for o in out]
    errors = sum(1 for o in out if o[1] != 200)
    res = pct(lat)
    res.update({"workers": workers, "throughput_rps": len(lat) / wall, "errors": errors})
    return res


# ---- D: batch scoring throughput ----
def bench_batch(test, sizes=(1_000, 10_000, 42_000)):
    pre = joblib.load(ART / "preprocessor.joblib")
    model = joblib.load(ART / "model.joblib")
    pre.transform(test[RAW_FEATURES].iloc[:100])           # warm-up
    out = {}
    for n in sizes:
        X = test[RAW_FEATURES].iloc[:n]
        t = time.perf_counter()
        model.predict_proba(pre.transform(X))
        dt = time.perf_counter() - t
        out[str(len(X))] = {"seconds": dt, "records_per_sec": len(X) / dt}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000/predict")
    ap.add_argument("--n", type=int, default=2000, help="timed sequential requests")
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--n-concurrent", type=int, default=2000)
    args = ap.parse_args()

    health = requests.get(args.url.replace("/predict", "/health"), timeout=5).json()
    assert health["status"] == "ok", f"API not healthy: {health}"

    _, _, test = temporal_split(load_data())
    result = {"hardware": hardware_info(), "model_version": health["model_version"]}

    print("A. model-only (in-process)...")
    result["A_model_only"] = bench_model_only(test, args.n)

    print("B. HTTP sequential...")
    payloads = make_payloads(test, args.n + args.warmup)
    result["B_http_sequential"], lat = bench_http_sequential(args.url, payloads, args.warmup)

    print("C. HTTP concurrent...")
    result["C_http_concurrent"] = {}
    for w in (4, 16):
        pl = make_payloads(test, args.n_concurrent + args.warmup, seed=w)
        result["C_http_concurrent"][f"{w}_workers"] = bench_http_concurrent(
            args.url, pl, w, args.warmup)

    print("D. batch throughput...")
    result["D_batch"] = bench_batch(test)

    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "figures").mkdir(exist_ok=True)
    json.dump(result, open(REPORTS / "benchmark.json", "w"), indent=2)

    plt.figure(figsize=(7, 4))
    plt.hist(lat, bins=60)
    for p, c in ((50, "g"), (95, "orange"), (99, "r")):
        plt.axvline(np.percentile(lat, p), color=c, ls="--", label=f"p{p}")
    plt.xlabel("End-to-end latency (ms)"); plt.ylabel("Requests")
    plt.title(f"/predict latency, sequential, n={len(lat)}")
    plt.legend(); plt.tight_layout()
    plt.savefig(REPORTS / "figures" / "latency_hist.png", dpi=150); plt.close()

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()