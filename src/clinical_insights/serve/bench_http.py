"""Phase 6 step 2: the API on a CPU, measured through HTTP (docs/serving_plan.md).

    python -m clinical_insights.serve.bench_http run --data DIR --out FILE \\
        [--models teacher,student] [--threads 4] [--n 256] [--repeats 5]

For each model, one at a time, so they never compete for the CPU or memory:
  1. Download the files first (timed on its own), then go offline, so the startup time is
     loading only, not network.
  2. Start the server (uvicorn, one worker, CONTEXT_THREADS) as a separate process and wait
     for /health: seconds from process start to ready, and the server's memory once loaded.
  3. Send the same n dev examples through HTTP, at batch 1 (one item per request) and batch
     32. Timing as experiment E: one warm-up pass, then the median of repeated passes. One
     keep-alive connection, like a client that reuses it.
  4. Read the server's peak memory, then stop it.
  5. In a fresh process, call the engine directly on the same batches: the same work
     (tokenising, the model, softmax) minus HTTP, JSON and validation. HTTP minus direct is
     what the API layer costs.
  6. Check that HTTP and direct calls return the same labels.

Memory is read from /proc (Linux, as on Kaggle); elsewhere it is recorded as null.
The test split is never read.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

BATCH_SIZES = (1, 32)


def proc_status_mb(pid: int | str, field: str) -> float | None:
    """VmRSS (current) or VmHWM (peak) resident memory of a process in MB; Linux only."""
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith(field + ":"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return None


def dev_items(data: Path, n: int) -> list[dict]:
    """n in-scope dev examples spread evenly over the split (as experiment E). Read here
    rather than through context.train, which imports torch: the client stays light."""
    from clinical_insights.context.bench import sample
    with (data / "maccrobat_context.jsonl").open(encoding="utf-8") as f:
        dev = [x for x in map(json.loads, f) if x["split"] == "dev" and x["in_scope"]]
    return [{"sentence": x["sentence"], "start": x["start"], "end": x["end"]}
            for x in sample(dev, n)]


def time_batches(call: Callable[[list[dict]], list[dict]], items: list[dict], batch_size: int,
                 *, warmup: int, repeats: int) -> tuple[dict, list[dict]]:
    """Time full passes over `items` in batches; returns (timings, outputs of the last pass)."""
    batches = [items[k:k + batch_size] for k in range(0, len(items), batch_size)]
    passes, requests, out = [], [], []
    for r in range(warmup + repeats):
        out, req = [], []
        t0 = time.perf_counter()
        for b in batches:
            t1 = time.perf_counter()
            out.extend(call(b))
            req.append(time.perf_counter() - t1)
        if r >= warmup:
            passes.append(time.perf_counter() - t0)
            requests.extend(req)
    med = statistics.median(passes)
    q = statistics.quantiles(requests, n=20) if len(requests) > 1 else requests * 19
    return {"ms_per_entity": 1000 * med / len(items), "entities_per_s": len(items) / med,
            "pass_seconds": passes, "call_ms_p50": 1000 * statistics.median(requests),
            "call_ms_p95": 1000 * q[18], "calls_per_pass": len(batches)}, out


def compare(http_out: list[dict], direct_out: list[dict]) -> dict:
    labels = ("present", "absent", "uncertain")
    diff = max(abs(h["scores"][k] - d["scores"][k])
               for h, d in zip(http_out, direct_out, strict=True) for k in labels)
    return {"n": len(http_out),
            "labels_differ": sum(h["label"] != d["label"]
                                 for h, d in zip(http_out, direct_out, strict=True)),
            "max_abs_score_diff": diff}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def download(name: str) -> float:
    from huggingface_hub import snapshot_download

    from clinical_insights.serve.settings import MODELS
    repo, revision = MODELS[name]
    t0 = time.perf_counter()
    snapshot_download(repo, revision=revision)
    return time.perf_counter() - t0


def measure_http(name: str, items: list[dict], *, threads: int, warmup: int, repeats: int,
                 log: Path) -> tuple[dict, list[dict]]:
    import httpx

    port = free_port()
    env = {**os.environ, "CONTEXT_MODELS": name, "CONTEXT_THREADS": str(threads),
           "HF_HUB_OFFLINE": "1"}
    cmd = [sys.executable, "-m", "uvicorn", "clinical_insights.serve.app:app",
           "--host", "127.0.0.1", "--port", str(port), "--workers", "1"]
    with log.open("w") as logf:
        t0 = time.perf_counter()
        server = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
        try:
            base = f"http://127.0.0.1:{port}"
            with httpx.Client(base_url=base, timeout=600) as client:
                while True:
                    if server.poll() is not None:
                        raise RuntimeError(f"server exited with {server.returncode}; see {log}")
                    try:
                        if client.get("/health").status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    if time.perf_counter() - t0 > 900:
                        raise TimeoutError("server not ready after 900 s")
                    time.sleep(0.2)
                startup = time.perf_counter() - t0
                rss_ready = proc_status_mb(server.pid, "VmRSS")
                info = client.get("/models").json()["models"][0]

                def call(batch):
                    r = client.post("/context", json={"model": name, "items": batch})
                    r.raise_for_status()
                    return r.json()["results"]

                rows, outs = {}, {}
                for bs in BATCH_SIZES:
                    rows[f"batch{bs}"], outs[bs] = time_batches(call, items, bs, warmup=warmup,
                                                                repeats=repeats)
            peak = proc_status_mb(server.pid, "VmHWM")
        finally:
            server.terminate()
            try:
                server.wait(60)
            except subprocess.TimeoutExpired:
                server.kill()
    return {"model": info, "startup_seconds": startup, "server_rss_ready_mb": rss_ready,
            "server_peak_rss_mb": peak, **rows}, outs[max(BATCH_SIZES)]


def direct(name: str, data: Path, out: Path, *, n: int, threads: int, warmup: int,
           repeats: int) -> None:
    """Run in its own process: the engine called in Python, no server."""
    from clinical_insights.serve.engines import load_engines
    from clinical_insights.serve.settings import Settings

    items = dev_items(data, n)
    rss_before = proc_status_mb("self", "VmRSS")
    engine = load_engines(Settings(models=(name,), threads=threads))[name]
    rss_ready = proc_status_mb("self", "VmRSS")
    rows, outs = {}, {}
    for bs in BATCH_SIZES:
        rows[f"batch{bs}"], outs[bs] = time_batches(engine.predict, items, bs, warmup=warmup,
                                                    repeats=repeats)
    result = {"rss_before_model_mb": rss_before, "rss_ready_mb": rss_ready,
              "peak_rss_mb": proc_status_mb("self", "VmHWM"), **rows,
              "outputs": outs[max(BATCH_SIZES)]}
    out.write_text(json.dumps(result))


def environment(threads: int) -> dict:
    from importlib.metadata import version

    from clinical_insights.context.bench import environment as torch_environment
    return {**torch_environment(threads),
            **{p: version(p) for p in ("fastapi", "uvicorn", "pydantic", "httpx")}}


def run(data: Path, out: Path, *, models: tuple[str, ...], threads: int, n: int,
        repeats: int, warmup: int = 1) -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)
    items = dev_items(data, n)
    result = {"environment": None, "n_examples": len(items), "warmup": warmup,
              "repeats": repeats, "batch_sizes": list(BATCH_SIZES),
              "git_commit": os.environ.get("GIT_COMMIT"), "models": {}}
    for name in models:
        print(f"[{name}] downloading", flush=True)
        dl = download(name)
        print(f"[{name}] HTTP", flush=True)
        http, http_out = measure_http(name, items, threads=threads, warmup=warmup,
                                      repeats=repeats, log=out.parent / f"server_{name}.log")
        print(f"[{name}] direct", flush=True)
        tmp = out.parent / f"direct_{name}.json"
        subprocess.check_call(
            [sys.executable, "-m", "clinical_insights.serve.bench_http", "direct",
             "--model", name, "--data", str(data), "--out", str(tmp), "--n", str(n),
             "--threads", str(threads), "--repeats", str(repeats), "--warmup", str(warmup)],
            env={**os.environ, "HF_HUB_OFFLINE": "1"})
        d = json.loads(tmp.read_text())
        tmp.unlink()
        check = compare(http_out, d.pop("outputs"))
        overhead = {f"batch{bs}_ms_per_entity": http[f"batch{bs}"]["ms_per_entity"]
                    - d[f"batch{bs}"]["ms_per_entity"] for bs in BATCH_SIZES}
        result["models"][name] = {"download_seconds": dl, "http": http, "direct": d,
                                  "http_minus_direct": overhead, "http_vs_direct": check}
        for bs in BATCH_SIZES:
            print(f"[{name}] batch {bs}: HTTP {http[f'batch{bs}']['ms_per_entity']:.1f} "
                  f"vs direct {d[f'batch{bs}']['ms_per_entity']:.1f} ms/entity", flush=True)
        print(f"[{name}] startup {http['startup_seconds']:.1f} s, server peak RSS "
              f"{http['server_peak_rss_mb']} MB; labels differ {check['labels_differ']}",
              flush=True)
        out.write_text(json.dumps(result, indent=1) + "\n")  # keep partial results
    result["environment"] = environment(threads)  # imports torch: after the measurements
    out.write_text(json.dumps(result, indent=1) + "\n")
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "direct"):
        p = sub.add_parser(name)
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--n", type=int, default=256, help="dev examples sent")
        p.add_argument("--repeats", type=int, default=5)
        p.add_argument("--warmup", type=int, default=1)
        if name == "run":
            p.add_argument("--models", default="teacher,student")
        else:
            p.add_argument("--model", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "run":
        run(args.data, args.out, models=tuple(args.models.split(",")), threads=args.threads,
            n=args.n, repeats=args.repeats, warmup=args.warmup)
    else:
        direct(args.model, args.data, args.out, n=args.n, threads=args.threads,
               warmup=args.warmup, repeats=args.repeats)


if __name__ == "__main__":
    main()
