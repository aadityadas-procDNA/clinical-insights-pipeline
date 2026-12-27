"""Phase 6, checks after step 2 (docs/serving_plan.md, "Step 2 checks").

Step 2 left three questions. Each subcommand answers one; all run on the same Kaggle CPU
kernel as experiment E's own benchmark, so every number in the comparison comes from one
machine.

    # 1 and 2: where does one call spend its time, and does a worker thread change it?
    python -m clinical_insights.serve.bench_checks path --model student --data DIR --out FILE
    # 3: 1 worker x 4 threads vs 2 workers x 2 threads, with 1 and 4 clients at once
    python -m clinical_insights.serve.bench_checks load --models teacher,student \\
        --data DIR --out FILE

`path`, for one model in a fresh process, on the same dev examples and batches as step 2:
  - forward only: the model on ready-made tensors, timed as experiment E did (E used random
    weights; speed does not depend on the weights, so the two should agree);
  - tokenising only: context.inputs.encode for every item;
  - the engine's full predict (tokenise, build tensors, model, softmax), called on the main
    thread and from a worker thread, alternating so slow drift hits both equally. FastAPI
    runs plain `def` endpoints on worker threads, so a difference here is part of what HTTP
    seemed to cost in step 2.
If forward only is slow at batch 32 too, the machine is the cause, not our code.

`load`: uvicorn with --workers W and CONTEXT_THREADS T, and C clients sending one item per
request at the same time, each taking the next unsent example. Each request opens a new
connection: with keep-alive, a client stays on the worker that accepted its connection, and
2 clients could both land on one worker. Reported: throughput (entities per second for the
server), latency (p50 and p95 of each request), CPU seconds each worker used (from /proc),
and the server's total memory (one model copy per worker).

Memory and CPU time come from /proc (Linux, as on Kaggle). The test split is never read.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

from clinical_insights.serve.bench_http import (
    BATCH_SIZES,
    dev_items,
    download,
    free_port,
    proc_status_mb,
)

LOAD_CONFIGS = ((1, 4), (2, 2))  # (workers, threads per worker): workers x threads = 4 cores
CLIENTS = (1, 4)


# ---------- pure helpers (tested) ----------

def cpu_seconds_from_stat(stat: str, ticks_per_s: int) -> float:
    """User + system CPU seconds from the text of /proc/<pid>/stat. The process name (field 2)
    is in parentheses and may contain spaces or ')', so split after the last ')'."""
    fields = stat[stat.rindex(")") + 2:].split()
    utime, stime = int(fields[11]), int(fields[12])  # fields 14 and 15 of the full line
    return (utime + stime) / ticks_per_s


def alternate_passes(calls: dict[str, Callable[[list[dict]], object]], batches: list[list[dict]],
                     *, warmup: int, repeats: int) -> dict[str, list[float]]:
    """Seconds per full pass for each named call, interleaved: the order flips every repeat
    (A B, B A, A B, ...), so a machine that slows down or speeds up affects both alike."""
    def one(call):
        t0 = time.perf_counter()
        for b in batches:
            call(b)
        return time.perf_counter() - t0

    names = list(calls)
    for _ in range(warmup):
        for name in names:
            one(calls[name])
    out = {name: [] for name in names}
    for r in range(repeats):
        for name in (names if r % 2 == 0 else names[::-1]):
            out[name].append(one(calls[name]))
    return out


def run_clients(make_call: Callable[[], Callable[[dict], object]], items: list[dict],
                clients: int) -> tuple[float, list[float]]:
    """`clients` threads send every item once between them, one item per call, each thread
    taking the next unsent one. Returns (wall seconds, per-call latencies in seconds).
    make_call() builds one client's sender (its own HTTP client), called inside its thread;
    its close(), if any, runs when the thread is done."""
    counter = itertools.count()
    latencies: list[float] = []
    lock = threading.Lock()

    def client() -> None:
        call = make_call()
        try:
            while (k := next(counter)) < len(items):
                t0 = time.perf_counter()
                call(items[k])
                dt = time.perf_counter() - t0
                with lock:
                    latencies.append(dt)
        finally:
            if hasattr(call, "close"):
                call.close()

    t0 = time.perf_counter()
    with ThreadPoolExecutor(clients) as ex:
        for f in [ex.submit(client) for _ in range(clients)]:
            f.result()  # re-raises a client's exception here
    return time.perf_counter() - t0, latencies


def percentile_ms(values: list[float], q: int) -> float:
    """q-th percentile (q in 1..99) in milliseconds."""
    if len(values) == 1:
        return 1000 * values[0]
    return 1000 * statistics.quantiles(values, n=100)[q - 1]


def ms_per_entity(pass_seconds: list[float], n: int) -> float:
    return 1000 * statistics.median(pass_seconds) / n


# ---------- machine description ----------

def environment(threads: int) -> dict:
    """bench.environment plus what decides CPU speed: which vector instructions the CPU has
    and which ones PyTorch uses (e.g. AVX512 vs AVX2), and its threading library."""
    import torch

    from clinical_insights.context.bench import environment as torch_environment
    flags = []
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("flags"):
                have = set(line.split(":", 1)[1].split())
                flags = [f for f in ("avx2", "fma", "avx512f", "avx512_vnni", "avx512_bf16",
                                     "amx_tile") if f in have]
                break
    except OSError:
        pass
    return {**torch_environment(threads), "cpu_flags": flags,
            "torch_cpu_capability": torch.backends.cpu.get_cpu_capability(),
            "torch_parallel_info": torch.__config__.parallel_info()}


# ---------- check 1 and 2: one call, broken down ----------

def path(name: str, data: Path, out: Path, *, n: int, threads: int, warmup: int,
         repeats: int) -> dict:
    import torch

    from clinical_insights.context.bench import make_batches, time_passes
    from clinical_insights.context.inputs import encode
    from clinical_insights.serve.engines import load_engines
    from clinical_insights.serve.settings import Settings

    items = dev_items(data, n)
    engine = load_engines(Settings(models=(name,), threads=threads))[name]
    clf = engine.clf
    result = {"model": engine.info, "n_examples": len(items), "warmup": warmup,
              "repeats": repeats, "git_commit": os.environ.get("GIT_COMMIT")}
    with ThreadPoolExecutor(1) as pool:  # one reused worker thread, as FastAPI's threadpool
        result["torch_threads_main"] = torch.get_num_threads()
        result["torch_threads_worker"] = pool.submit(torch.get_num_threads).result()

        def tokenise_all(batch):
            for it in batch:
                encode(clf.tokenizer, it["sentence"], it["start"], it["end"], clf.max_length)

        for bs in BATCH_SIZES:
            batches = [items[k:k + bs] for k in range(0, len(items), bs)]
            tensors, mean_tokens = make_batches(clf.tokenizer, items, bs, clf.max_length)
            forward = time_passes(clf.model, tensors, warmup=warmup, repeats=repeats)
            passes = alternate_passes(
                {"predict_main": engine.predict,
                 "predict_worker": lambda b: pool.submit(engine.predict, b).result(),
                 "tokenise_only": tokenise_all},
                batches, warmup=warmup, repeats=repeats)
            row = {"forward_only": forward, **passes}
            result[f"batch{bs}"] = {
                **{f"{k}_ms_per_entity": ms_per_entity(v, len(items)) for k, v in row.items()},
                "pass_seconds": row, "mean_tokens": mean_tokens}
            print(f"[{name}] batch {bs}: " + ", ".join(
                f"{k} {ms_per_entity(v, len(items)):.1f}" for k, v in row.items())
                + " ms/entity", flush=True)
    result["environment"] = environment(threads)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1) + "\n")
    return result


# ---------- check 3: workers under concurrent load ----------

def worker_pids(server_pid: int) -> list[int]:
    """The processes doing inference: with --workers 1 uvicorn serves in its own process;
    with more, the parent only supervises and each child is a worker. Children holding a
    model use hundreds of MB, which tells them apart from small helper processes."""
    children = []
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            text = stat.read_text()
        except OSError:
            continue
        if int(text[text.rindex(")") + 2:].split()[1]) == server_pid:
            pid = int(stat.parent.name)
            if (proc_status_mb(pid, "VmRSS") or 0) > 200:
                children.append(pid)
    return sorted(children) or [server_pid]


def cpu_seconds(pid: int) -> float:
    return cpu_seconds_from_stat(Path(f"/proc/{pid}/stat").read_text(),
                                 os.sysconf("SC_CLK_TCK"))


@contextmanager
def serve(name: str, *, workers: int, threads: int,
          log: Path) -> Iterator[tuple[str, float, int]]:
    """Start uvicorn offline, wait until every worker has finished loading (each logs
    "Application startup complete."), yield (base URL, seconds to ready, server pid), then
    stop it."""
    import httpx

    port = free_port()
    env = {**os.environ, "CONTEXT_MODELS": name, "CONTEXT_THREADS": str(threads),
           "HF_HUB_OFFLINE": "1"}
    cmd = [sys.executable, "-m", "uvicorn", "clinical_insights.serve.app:app",
           "--host", "127.0.0.1", "--port", str(port), "--workers", str(workers)]
    with log.open("w") as logf:
        t0 = time.perf_counter()
        server = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)
        try:
            base = f"http://127.0.0.1:{port}"
            while log.read_text().count("Application startup complete.") < workers:
                if server.poll() is not None:
                    raise RuntimeError(f"server exited with {server.returncode}; see {log}")
                if time.perf_counter() - t0 > 900:
                    raise TimeoutError("server not ready after 900 s")
                time.sleep(0.2)
            httpx.get(f"{base}/health", timeout=60).raise_for_status()
            yield base, time.perf_counter() - t0, server.pid
        finally:
            server.terminate()
            try:
                server.wait(60)
            except subprocess.TimeoutExpired:
                server.kill()


def measure_load(name: str, items: list[dict], *, workers: int, threads: int,
                 clients: tuple[int, ...], repeats: int, log: Path) -> dict:
    import httpx

    with serve(name, workers=workers, threads=threads, log=log) as (base, startup, pid):
        pids = worker_pids(pid)

        class Sender:
            """One client. Connection: close, so the OS hands each request to whichever
            worker accepts it."""

            def __init__(self):
                self.http = httpx.Client(base_url=base, timeout=600,
                                         headers={"Connection": "close"})

            def __call__(self, item):
                r = self.http.post("/context", json={"model": name, "items": [item]})
                r.raise_for_status()

            def close(self):
                self.http.close()

        rows = {}
        for c in clients:
            run_clients(Sender, items[:32], c)  # warm-up: reaches every worker
            cpu0 = [cpu_seconds(p) for p in pids]
            own0 = time.process_time()
            walls, lats = [], []
            for _ in range(repeats):
                wall, lat = run_clients(Sender, items, c)
                walls.append(wall)
                lats.extend(lat)
            used = [cpu_seconds(p) - c0 for p, c0 in zip(pids, cpu0, strict=True)]
            rows[f"clients{c}"] = {
                "entities_per_s": len(items) / statistics.median(walls),
                "pass_seconds": walls,
                "latency_ms_p50": percentile_ms(lats, 50),
                "latency_ms_p95": percentile_ms(lats, 95),
                "worker_cpu_seconds": used,
                "server_cpu_ms_per_entity": 1000 * sum(used) / (len(items) * repeats),
                "client_cpu_seconds": time.process_time() - own0}
            print(f"[{name}] {workers} worker(s) x {threads} threads, {c} client(s): "
                  f"{rows[f'clients{c}']['entities_per_s']:.1f} entities/s, latency p50 "
                  f"{rows[f'clients{c}']['latency_ms_p50']:.0f} ms, p95 "
                  f"{rows[f'clients{c}']['latency_ms_p95']:.0f} ms, worker CPU s "
                  f"{[round(u, 1) for u in used]}", flush=True)
        rss = [proc_status_mb(p, "VmRSS") for p in pids]
    return {"workers": workers, "threads": threads, "startup_seconds": startup,
            "worker_processes": len(pids),
            "server_rss_mb_total": None if None in rss else sum(rss), **rows}


def load(data: Path, out: Path, *, models: tuple[str, ...], n: int, repeats: int) -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)
    items = dev_items(data, n)
    result = {"environment": None, "n_examples": len(items), "repeats": repeats,
              "items_per_request": 1, "clients": list(CLIENTS),
              "configs": [list(c) for c in LOAD_CONFIGS],
              "git_commit": os.environ.get("GIT_COMMIT"), "models": {}}
    for name in models:
        download(name)
        result["models"][name] = [
            measure_load(name, items, workers=w, threads=t, clients=CLIENTS, repeats=repeats,
                         log=out.parent / f"server_{name}_w{w}t{t}.log")
            for w, t in LOAD_CONFIGS]
        out.write_text(json.dumps(result, indent=1) + "\n")  # keep partial results
    result["environment"] = environment(max(t for _, t in LOAD_CONFIGS))
    out.write_text(json.dumps(result, indent=1) + "\n")
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("path", help="one call broken down; main vs worker thread")
    p.add_argument("--model", required=True)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--warmup", type=int, default=1)
    q = sub.add_parser("load", help="workers x threads under concurrent clients")
    q.add_argument("--models", default="teacher,student")
    for s in (p, q):
        s.add_argument("--data", type=Path, required=True)
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--n", type=int, default=256, help="dev examples")
        s.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args(argv)
    if args.cmd == "path":
        path(args.model, args.data, args.out, n=args.n, threads=args.threads,
             warmup=args.warmup, repeats=args.repeats)
    else:
        load(args.data, args.out, models=tuple(args.models.split(",")), n=args.n,
             repeats=args.repeats)


if __name__ == "__main__":
    main()
