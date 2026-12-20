"""Download raw corpora, checksummed.

    uv run python -m clinical_insights.data.download            # into data/raw/
    uv run python -m clinical_insights.data.download --out DIR

Why checksums: data/manifest.json stores each file's SHA-256. The first run
records it; every later run (Colab, Kaggle, a reviewer's laptop) must match
or the script stops, so everyone trains and tests on the same bytes.
Standard library only, so it runs before anything is installed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path

from clinical_insights.paths import MANIFEST, RAW_DIR

USER_AGENT = "clinical-insights-pipeline-data-download"

# (local path under the output dir, url, md5 published by the source or None)
FILES = [
    # MACCROBAT2020, figshare DOI 10.6084/m9.figshare.9764942.v2, CC BY 4.0.
    ("maccrobat/MACCROBAT2020.zip",
     "https://ndownloader.figshare.com/files/21489405",
     "9d090f3e0719e77e7a33c38750548bb8"),
    # Out-of-domain tests (phase 4). BioScope, CC BY 2.0: the canonical host; the
    # older rgai.sed.hu URL in bigbio/bioscope fails TLS hostname verification.
    ("bioscope/bioscope.zip",
     "https://rgai.inf.u-szeged.hu/sites/rgai.inf.u-szeged.hu/files/bioscope.zip", None),
    # NegEx evaluation set (Chapman et al.), de-identified discharge-summary
    # sentences. The repository has NO licence: used for evaluation only, never
    # committed or redistributed; only aggregate scores are published.
    ("negex/rsAnnotations-1-120-random.txt",
     "https://raw.githubusercontent.com/chapmanbe/negex/master/rsAnnotations-1-120-random.txt",
     None),
    # scispaCy biomedical pipeline (Apache 2.0), NER for BioScope entities.
    ("models/en_core_sci_sm-0.5.4.tar.gz",
     "https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/"
     "en_core_sci_sm-0.5.4.tar.gz", None),
]


def digest(path: Path, algo: str) -> str:
    h = hashlib.new(algo)
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as r, tmp.open("wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    os.replace(tmp, dest)  # only a complete file ever gets the final name


def main(out: Path) -> None:
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    for rel, url, md5 in FILES:
        dest = out / rel
        if not dest.exists():
            print(f"downloading {rel}")
            fetch(url, dest)
        if md5 and digest(dest, "md5") != md5:
            raise SystemExit(f"{rel}: MD5 does not match the source's published value")
        sha = digest(dest, "sha256")
        known = manifest.get(rel, {}).get("sha256")
        if known and known != sha:
            raise SystemExit(f"{rel}: SHA-256 differs from data/manifest.json; "
                             "the source changed or the download is corrupt")
        manifest[rel] = {"url": url, "sha256": sha, "bytes": dest.stat().st_size}
        print(f"ok  {rel}  {dest.stat().st_size:>9,} bytes  sha256 {sha[:12]}")
    MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=RAW_DIR)
    main(ap.parse_args().out)
