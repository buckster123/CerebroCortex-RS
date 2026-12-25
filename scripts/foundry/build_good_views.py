#!/usr/bin/env python3
"""
Good-View Multi-Observation Dataset Builder for Platonic Text-JEPA (`CHARTER.md` `D19`, Slice `P4`).

Grounded on Balestriero & LeCun (`arXiv:2610.39302` §3.2 & §4.4 — "Trimming is the knob that matters"):
  - Never treats two random masks of a single string as a semantic view pair.
  - Assembles tuples of DISTINCT observations `(x^(1), x^(2), ...)` of the same underlying world
    or software state:
      1. Visual Scene Multi-Captions (`COCO` / `Flickr30k` / `Recap` JSON/JSONL): groups independent
         human/VLM captions by `image_id` and draws 2 global spans (`50-100%` tokens) + up to 6 local
         spans (`15-50%` tokens) across DISTINCT captions of the same scene.
      2. Permissive Rust / Systems Code Good Views (`--rust-dir`): pairs `(doc-comment / module contract)`
         with `(item signature + implementation body)` of the same symbol so the encoder learns
         functional software semantics invariant to surface syntax.

Zero third-party Python dependencies required (`python3 -I` stdlib compatible).

Usage:
  # $0.00 offline synthetic + local Rust repo smoke dataset:
  python3 -I scripts/foundry/build_good_views.py --export-synthetic --rust-dir crates/ \
      --out /tmp/platonic_good_views.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path


def sample_contiguous_span(text: str, min_frac: float, max_frac: float, rng: random.Random) -> str:
    words = text.strip().split()
    if len(words) <= 4:
        return text.strip()
    frac = rng.uniform(min_frac, max_frac)
    span_len = max(4, min(len(words), int(round(len(words) * frac))))
    start = rng.randint(0, len(words) - span_len)
    return " ".join(words[start : start + span_len])


def build_multiview_record(
    rec_id: str,
    domain: str,
    distinct_observations: list[str],
    rng: random.Random,
) -> dict[str, object] | None:
    cleaned = [obs.strip() for obs in distinct_observations if len(obs.strip()) >= 16]
    # Deduplicate exact strings while preserving order so views come from distinct observations.
    unique_obs = list(dict.fromkeys(cleaned))
    if len(unique_obs) < 2:
        return None

    g1_src, g2_src = rng.sample(unique_obs, 2)
    # `MSG-031` §2 Asymmetric-Length Guard (~30% of tuples): pair a short `4..14`-word keyword/header
    # query span against an untrimmed full multi-paragraph view so `[CLS]` attention entropy (`ln L`)
    # cancels out as a modality nuisance under Proposition 3 (`arXiv:2610.39302`)!
    if rng.random() < 0.30:
        w1 = g1_src.strip().split()
        q_len = min(len(w1), rng.randint(4, 14))
        q_start = rng.randint(0, max(0, len(w1) - q_len))
        short_query_view = " ".join(w1[q_start : q_start + q_len])
        global_views = [
            short_query_view if len(short_query_view) >= 8 else g1_src.strip(),
            g2_src.strip(),
        ]
    else:
        global_views = [
            sample_contiguous_span(g1_src, 0.55, 1.00, rng),
            sample_contiguous_span(g2_src, 0.55, 1.00, rng),
        ]
    local_views = []
    for idx in range(6):
        src = unique_obs[idx % len(unique_obs)]
        local_views.append(sample_contiguous_span(src, 0.18, 0.50, rng))

    return {
        "id": rec_id,
        "domain": domain,
        "global_views": global_views,
        "local_views": local_views,
    }


def harvest_coco_captions(coco_json_path: Path, rng: random.Random) -> list[dict[str, object]]:
    raw = json.loads(coco_json_path.read_text(encoding="utf-8"))
    by_img: dict[str, list[str]] = defaultdict(list)
    annotations = raw.get("annotations", raw if isinstance(raw, list) else [])
    for ann in annotations:
        if isinstance(ann, dict) and "image_id" in ann and "caption" in ann:
            by_img[str(ann["image_id"])].append(str(ann["caption"]))

    out = []
    for img_id, caps in sorted(by_img.items()):
        rec = build_multiview_record(f"coco:{img_id}", "visual_scene", caps, rng)
        if rec is not None:
            out.append(rec)
    return out


_RUST_DOC_AND_ITEM_RE = re.compile(
    r"((?:^\s*///[^\n]*\n){2,})\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?"
    r"(fn|struct|enum|trait)\s+([A-Za-z0-9_]+)[^{;]*\{",
    re.MULTILINE,
)


def extract_brace_block(src: str, open_brace_idx: int, max_chars: int = 1800) -> str:
    depth = 0
    end = min(len(src), open_brace_idx + max_chars)
    for idx in range(open_brace_idx, end):
        ch = src[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth <= 0:
                return src[open_brace_idx : idx + 1]
    return src[open_brace_idx:end]


def harvest_rust_good_views(rust_dir: Path, rng: random.Random) -> list[dict[str, object]]:
    out = []
    if not rust_dir.exists():
        return out
    for rs_path in sorted(rust_dir.rglob("*.rs")):
        try:
            src = rs_path.read_text(encoding="utf-8")
        except OSError:
            continue
        for match in _RUST_DOC_AND_ITEM_RE.finditer(src):
            raw_docs, kind, name = match.group(1), match.group(2), match.group(3)
            doc_text = " ".join(
                line.strip().lstrip("/").strip()
                for line in raw_docs.splitlines()
                if line.strip().lstrip("/").strip()
            )
            brace_pos = match.end() - 1
            impl_body = extract_brace_block(src, brace_pos)
            sig_and_body = src[match.end(1) : brace_pos].strip() + " " + " ".join(impl_body.split())
            rec = build_multiview_record(
                f"rust:{rs_path.name}:{kind}:{name}",
                "systems_code",
                [doc_text, sig_and_body],
                rng,
            )
            if rec is not None:
                out.append(rec)
    return out


def build_synthetic_tuples(count: int, rng: random.Random) -> list[dict[str, object]]:
    scenes = [
        [
            "An oscilloscope trace showing a clean 440 Hz sinusoidal acoustic carrier wave on channel one.",
            "Laboratory bench display measuring a steady A4 harmonic sine signal without clipping distortion.",
            "Audio frequency analyzer locked onto a 440 hertz fundamental tone in time-domain view.",
        ],
        [
            "Orthogonal Procrustes rotation aligning visual ViT patch embeddings onto a semantic text sphere.",
            "Closed-form Stiefel manifold SVD projection mapping multi-modal latents without nullspace collapse.",
            "Isometric cross-modal hub alignment preserving isotropic Gaussian Epps-Pulley geometry.",
        ],
        [
            "Raspberry Pi 5 edge node reporting elevated CPU thermal sensor telemetry and GTT memory pressure.",
            "Somatic hardware vitals stream flagging an acute temperature and RAM utilization spike on an ARM64 host.",
            "Embedded Linux colony node crossing the behavioral timescale synaptic plasticity hazard threshold.",
        ],
    ]
    out = []
    for idx in range(count):
        obs = scenes[idx % len(scenes)]
        rec = build_multiview_record(f"synthetic:{idx}", "synthetic_platonic", obs, rng)
        if rec is not None:
            out.append(rec)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Platonic Good-View multi-observation JSONL.")
    parser.add_argument("--coco-captions", type=Path, default=None, help="Path to COCO captions_*.json")
    parser.add_argument("--rust-dir", type=Path, default=None, help="Permissive MIT/Apache Rust source root")
    parser.add_argument("--export-synthetic", action="store_true", help="Emit deterministic synthetic tuples ($0)")
    parser.add_argument("--synthetic-count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", type=Path, required=True, help="Destination .jsonl file")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    records: list[dict[str, object]] = []
    if args.export_synthetic:
        records.extend(build_synthetic_tuples(args.synthetic_count, rng))
    if args.rust_dir is not None:
        records.extend(harvest_rust_good_views(args.rust_dir, rng))
    if args.coco_captions is not None:
        records.extend(harvest_coco_captions(args.coco_captions, rng))

    if not records:
        raise SystemExit("No Good-View tuples produced; pass --export-synthetic, --rust-dir, or --coco-captions.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"OK: wrote {len(records)} Good-View multi-observation tuples -> {args.out}")


if __name__ == "__main__":
    main()
