#!/usr/bin/env python3
"""Download MIT-licensed USC-ICT/ICT-FaceKit assets (stdlib only)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ICT_COMMIT_SHA = "da5f95a607f5e6b37755b38d3385d7f2853732e5"
RAW = f"https://raw.githubusercontent.com/USC-ICT/ICT-FaceKit/{ICT_COMMIT_SHA}"
CORE = ["LICENSE", "generic_neutral_mesh.obj", "vertex_indices.json"]
MINIMAL_EXPRESSIONS = ["jawOpen", "mouthSmile_L", "mouthSmile_R", "eyeBlink_L", "eyeBlink_R"]
# Optional per-file sha256 pins for verified assets (checked when present).
EXPECTED_SHA256: dict[str, str] = {}


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "face-director-trainer"})
    with urllib.request.urlopen(req, timeout=60) as r:  # noqa: S310 (fixed https host)
        return r.read()


def list_expressions() -> list[str]:
    api = f"https://api.github.com/repos/USC-ICT/ICT-FaceKit/contents/FaceXModel?ref={ICT_COMMIT_SHA}"
    items = json.loads(fetch(api))
    return sorted(i["name"] for i in items if i["name"].endswith(".obj") and i["name"] != "generic_neutral_mesh.obj")


def verify_download(name: str, data: bytes, expected_sha256: dict[str, str] | None = None) -> str:
    if not data:
        raise ValueError(f"empty download for {name}")
    digest = hashlib.sha256(data).hexdigest()
    expected = (expected_sha256 if expected_sha256 is not None else EXPECTED_SHA256).get(name)
    if expected is not None and digest != expected:
        raise ValueError(f"sha256 mismatch for {name}: got {digest}, expected {expected}")
    return digest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["minimal", "full"], default="minimal")
    ap.add_argument("--output-dir", type=Path, default=Path("assets/ict_facekit"))
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    base = f"{RAW}/FaceXModel"
    files = list(CORE)
    try:
        if args.mode == "minimal":
            files += [f"{n}.obj" for n in MINIMAL_EXPRESSIONS]
        else:
            files += [n for n in list_expressions() if n not in files]
    except (urllib.error.URLError, ValueError) as exc:
        print(f"error listing expressions: {exc}", file=sys.stderr)
        return 1
    for name in files:
        url = f"{RAW}/LICENSE" if name == "LICENSE" else f"{base}/{name}"
        try:
            data = fetch(url)
            digest = verify_download(name, data)
        except (urllib.error.URLError, ValueError) as exc:
            print(f"failed {url}: {exc}", file=sys.stderr)
            return 1
        (args.output_dir / name).write_bytes(data)
        print(f"downloaded {name} ({len(data)} bytes, sha256={digest})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
