"""Measure a built Docker image of the API, and compare the two engines' images (phase 6,
step 5). Standard library only: CI runs it with the runner's own Python, outside any image.

    python src/clinical_insights/serve/image_check.py measure --image context-api:onnx \\
        --engine onnx --out image_onnx.json
    python src/clinical_insights/serve/image_check.py compare image_onnx.json image_pytorch.json

measure: the image's size (uncompressed, and gzip-compressed, roughly what a registry stores
and a server downloads), how much of it is libraries and how much model files, its largest
packages. Then it loads the models in a container with no network at all (the image must be
self-contained), and runs the server: seconds until /health answers, the container's memory,
and every model's predictions for a fixed set of probe sentences.

compare: both engines must give the same label on every probe (the ONNX files were verified
against PyTorch on dev; this checks the images serve them the same way). Prints a Markdown
table and exits 1 on any label difference.

One run per image on whatever machine runs it: startup and memory are indications for that
machine, not benchmarks. Sizes are exact for the image built.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

# Written for this check, not taken from any dataset. Labels are not asserted (the models are
# not perfect); only that both engines agree.
PROBES = [
    {"sentence": "The patient denied chest pain.", "entity": "chest pain"},
    {"sentence": "She was admitted with fever and a productive cough.", "entity": "fever"},
    {"sentence": "The opacity may represent early pneumonia.", "entity": "pneumonia"},
    {"sentence": "No evidence of pulmonary embolism was found.", "entity": "pulmonary embolism"},
    {"sentence": "Rule out myocardial infarction.", "entity": "myocardial infarction"},
    {"sentence": "His mother had breast cancer.", "entity": "breast cancer"},
    {"sentence": "The rash resolved after two days.", "entity": "rash"},
    {"sentence": "No fever on admission, but fever developed on day 3.", "entity": "fever",
     "occurrence": 2},
    {"sentence": "CT showed a 2 cm mass in the left lung.", "entity": "mass"},
    {"sentence": "Findings are suggestive of viral meningitis.", "entity": "viral meningitis"},
    {"sentence": "He reports headache but no nausea.", "entity": "headache"},
    {"sentence": "He reports headache but no nausea.", "entity": "nausea"},
]

ENGINE_INFO = {"onnx": "onnxruntime", "pytorch": "pytorch"}  # image ENGINE -> /models engine

# Run inside the image: bytes per top-level entry of site-packages, and of the model files
# (HF_HOME; the cache's symlinks are not followed, so each file counts once).
SIZES_CODE = """
import json, os, sysconfig
def size(path):
    if os.path.isfile(path):
        return os.path.getsize(path)
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs
               if not os.path.islink(os.path.join(d, f)))
root = sysconfig.get_paths()["purelib"]
print(json.dumps({"packages": {n: size(os.path.join(root, n)) for n in os.listdir(root)},
                  "models": size(os.environ["HF_HOME"])}))
"""

# Run inside the image with no network: load every model as the server does.
LOAD_CODE = """
import time
t = time.monotonic()
from clinical_insights.serve.engines import load_engines
from clinical_insights.serve.settings import Settings
engines = load_engines(Settings.from_env())
print(f"{time.monotonic() - t:.1f}", ",".join(sorted(engines)))
"""


def docker(*args: str) -> str:
    return subprocess.run(["docker", *args], check=True, text=True,
                          capture_output=True).stdout.strip()


def image_size(image: str) -> int:
    return int(docker("image", "inspect", "--format", "{{.Size}}", image))


def compressed_size(image: str) -> int:
    """Bytes of `docker save` through gzip (level 6, gzip's default). Registries store each
    layer gzip-compressed, so this is close to what a server downloads."""
    gz = zlib.compressobj(6, zlib.DEFLATED, 31)
    total = 0
    with subprocess.Popen(["docker", "save", image], stdout=subprocess.PIPE) as proc:
        assert proc.stdout is not None
        while chunk := proc.stdout.read(1 << 20):
            total += len(gz.compress(chunk))
    if proc.returncode:
        raise RuntimeError(f"docker save {image} failed")
    return total + len(gz.flush())


def largest_packages(sizes: dict[str, int], n: int = 8) -> list[list]:
    """The n biggest site-packages entries, [name, MB]; .dist-info folders skipped."""
    real = {k: v for k, v in sizes.items() if not k.endswith(".dist-info")}
    top = sorted(real.items(), key=lambda kv: -kv[1])[:n]
    return [[name, round(size / 1e6, 1)] for name, size in top]


def http_json(url: str, body: dict | None = None, timeout: float = 30) -> dict:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def wait_ready(base: str, timeout: float, alive=lambda: True) -> float:
    """Seconds until GET /health answers. `alive` reports whether the server is still running,
    so a crash fails at once instead of after the timeout."""
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        try:
            http_json(f"{base}/health", timeout=2)
            return round(time.monotonic() - start, 1)
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if not alive():
                raise RuntimeError("the server stopped before it was ready") from None
            time.sleep(0.5)
    raise TimeoutError(f"{base}/health did not answer within {timeout} s")


def probe(base: str) -> dict:
    """Every loaded model's engine and its predictions for PROBES."""
    out = {}
    for info in http_json(f"{base}/models")["models"]:
        resp = http_json(f"{base}/context", {"model": info["name"], "items": PROBES}, timeout=120)
        out[info["name"]] = {
            "engine": info["engine"], "revision": info["revision"],
            "predictions": [{"label": r["label"], "scores": r["scores"]}
                            for r in resp["results"]]}
    return out


def container_memory(name: str) -> dict:
    """The container's memory now and its peak, MB, from its cgroup (v2)."""
    def read(file: str) -> float | None:
        try:
            return round(int(docker("exec", name, "cat", f"/sys/fs/cgroup/{file}")) / 1e6)
        except (subprocess.CalledProcessError, ValueError):
            return None
    return {"current_mb": read("memory.current"), "peak_mb": read("memory.peak")}


def measure(image: str, engine: str, port: int, timeout: float) -> dict:
    sizes = json.loads(docker("run", "--rm", "--entrypoint", "python", image, "-c", SIZES_CODE))
    # --network none: no network interface at all, so a missing file fails here
    seconds, loaded = docker("run", "--rm", "--network", "none", "--entrypoint", "python",
                             image, "-c", LOAD_CODE).splitlines()[-1].split()
    result = {
        "image": image, "engine": engine, "models": loaded.split(","),
        "image_bytes": image_size(image),
        "compressed_bytes": compressed_size(image),
        "site_packages_mb": round(sum(sizes["packages"].values()) / 1e6, 1),
        "models_mb": round(sizes["models"] / 1e6, 1),
        "largest_packages": largest_packages(sizes["packages"]),
        "offline_load_s": float(seconds),
    }
    name = f"context-check-{engine}"
    base = f"http://127.0.0.1:{port}"
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)

    def alive() -> bool:
        return docker("inspect", "--format", "{{.State.Running}}", name) == "true"

    try:
        docker("run", "-d", "--name", name, "-p", f"{port}:8000", image)
        result["start_s"] = wait_ready(base, timeout, alive)
        result["predictions"] = probe(base)
        result["memory_after_probes"] = container_memory(name)
    except Exception:
        print(subprocess.run(["docker", "logs", name], capture_output=True, text=True).stderr
              [-4000:], file=sys.stderr)
        raise
    finally:
        subprocess.run(["docker", "rm", "-f", name], capture_output=True)

    wrong = {m: p["engine"] for m, p in result["predictions"].items()
             if p["engine"] != ENGINE_INFO[engine]}
    if wrong:
        raise RuntimeError(f"image built for {engine} served engines {wrong}")
    return result


def compare(results: list[dict]) -> tuple[str, bool]:
    """A Markdown report of the images side by side, and whether every model gave the same
    label on every probe in all of them."""
    def mb(x: int) -> str:
        return f"{x / 1e6:,.0f} MB"

    def row(label: str, values: list[str]) -> str:
        return f"| {label} | " + " | ".join(values) + " |"

    lines = [row("", [r["engine"] for r in results]),
             row("---", ["---"] * len(results)),
             row("Image size", [mb(r["image_bytes"]) for r in results]),
             row("Compressed (gzip)", [mb(r["compressed_bytes"]) for r in results]),
             row("of which libraries (site-packages)", [f"{r['site_packages_mb']:,.0f} MB"
                                                        for r in results]),
             row("of which model files", [f"{r['models_mb']:,.0f} MB" for r in results]),
             row("Models loaded, no network", [", ".join(r["models"]) for r in results]),
             row("Load time, no network", [f"{r['offline_load_s']} s" for r in results]),
             row("Container start to /health", [f"{r['start_s']} s" for r in results]),
             row("Memory after probes", [f"{r['memory_after_probes']['current_mb']} MB"
                                         for r in results]),
             row("Memory peak", [f"{r['memory_after_probes']['peak_mb']} MB" for r in results]),
             row("Largest packages", ["<br>".join(f"{n} {s:,.0f} MB"
                                                  for n, s in r["largest_packages"][:5])
                                      for r in results])]
    ok = True
    agree = ["", "| Model | Probes | Same label | Max prob diff |", "| --- | --- | --- | --- |"]
    models = sorted(set.intersection(*(set(r["predictions"]) for r in results)))
    if not models:
        ok = False
    for model in models:
        runs = [r["predictions"][model]["predictions"] for r in results]
        same, diff = 0, 0.0
        for preds in zip(*runs, strict=True):
            same += len({p["label"] for p in preds}) == 1
            for cls in preds[0]["scores"]:
                vals = [p["scores"][cls] for p in preds]
                diff = max(diff, max(vals) - min(vals))
        ok &= same == len(runs[0])
        agree.append(f"| {model} | {len(runs[0])} | {same} | {diff:.1e} |")
    verdict = ["", "All labels agree." if ok else "**Labels differ between the images.**"]
    return "\n".join(lines + agree + verdict), ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("measure", help="size, startup, memory and predictions of one image")
    m.add_argument("--image", required=True)
    m.add_argument("--engine", required=True, choices=sorted(ENGINE_INFO))
    m.add_argument("--port", type=int, default=8000)
    m.add_argument("--timeout", type=float, default=300)
    m.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("compare", help="the images side by side; exit 1 if labels differ")
    c.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()

    if args.command == "measure":
        result = measure(args.image, args.engine, args.port, args.timeout)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "predictions"}, indent=2))
    else:
        report, ok = compare([json.loads(p.read_text(encoding="utf-8")) for p in args.results])
        print(report)
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
