#!/usr/bin/env python3
"""STRODOX Blender 5.3.1 OptiX Cloud Worker (1 GPU = 1 long-lived Blender process).

Implements:
  (a) Startup probe (--probe): nvidia-smi GPU/driver check (>=570.26), Blender --probe asserting
      Cycles OPTIX GPU device (CPU disabled), bundled OIDN 2.5 library, denoising_use_gpu=True,
      zero missing external paths, and R2 upload bandwidth test.
  (b) Long-lived Blender worker loop (use_persistent_data=True, use_animated_seed=False, seed=0,
      scrambling_distance=1.0, auto_scrambling_distance=False, volume_bounces=0, 16-bit RGB PNG
      with AgX - Medium High Contrast, shot-tiered presets sharing diffuse_bounces=4).
  (c) Atomic 10-frame chunk claim / renew / complete against R2 ctl/<film>/<stage>/ via
      If-None-Match='*' and If-Match=<etag> (LEASE_TTL=900s, 1-3s jitter).
  (d) Immediate per-frame PNG magic-header verification (89 50 4E 47 0D 0A 1A 0A, non-zero size)
      and upload to R2 raw/<film>/<stage>/ before marking frame/chunk done.
  (e) Optional bundle staging (BUNDLE_PREFIX, e.g. bundles/rep_fuse_box_v7_slice): every object under the
      prefix is downloaded into WORK_DIR (default /work/bundle), deps.txt rows are sha256/size verified, and
      BLEND_PATH is resolved relative to WORK_DIR (or auto-detected as the single *_cloud_ready.blend) before
      Blender starts. A staged render_manifest.json maps every frame to its shot-tier preset.
      Without BUNDLE_PREFIX the v6 contract (absolute BLEND_PATH baked into the image) is unchanged.

Self-test (zero cloud spend, no live network/GPU required):
  py scripts/cinema/cloud/docker/worker.py --dry-run --no-live
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

MIN_BLENDER = (5, 3, 1)
MIN_DRIVER = (570, 26)
LEASE_TTL = 900
CHUNK_FRAMES = 10
JITTER_RANGE = (1.0, 3.0)
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
PROBE_BYTES = 1024 * 1024  # 1 MiB R2 upload bandwidth probe
DIFFUSE_BOUNCES = 4

CYCLES_BASE: dict[str, Any] = {
    "device": "GPU",
    "samples": 384,
    "use_adaptive_sampling": True,
    "adaptive_threshold": 0.015,
    "adaptive_min_samples": 32,
    "use_denoising": True,
    "denoiser": "OPENIMAGEDENOISE",
    "denoising_input_passes": "RGB_ALBEDO_NORMAL",
    "denoising_prefilter": "ACCURATE",
    "denoising_quality": "HIGH",
    "denoising_use_gpu": True,
    "use_animated_seed": False,
    "seed": 0,
    "scrambling_distance": 1.0,
    "auto_scrambling_distance": False,
    "volume_bounces": 0,
    "time_limit": 0.0,
    "diffuse_bounces": DIFFUSE_BOUNCES,
    "max_bounces": 12,
    "glossy_bounces": 4,
    "transmission_bounces": 8,
    "transparent_max_bounces": 8,
}

SHOT_PRESETS: dict[str, dict[str, Any]] = {
    "T1_WIDE": {
        "samples": 256,
        "adaptive_threshold": 0.020,
        "adaptive_min_samples": 32,
        "diffuse_bounces": DIFFUSE_BOUNCES,
        "glossy_bounces": 4,
        "transmission_bounces": 8,
        "transparent_max_bounces": 8,
    },
    "T2_MEDIUM": {
        "samples": 384,
        "adaptive_threshold": 0.015,
        "adaptive_min_samples": 32,
        "diffuse_bounces": DIFFUSE_BOUNCES,
        "glossy_bounces": 4,
        "transmission_bounces": 8,
        "transparent_max_bounces": 8,
    },
    "T3_MACRO_CHROME_GLASS": {
        "samples": 512,
        "adaptive_threshold": 0.010,
        "adaptive_min_samples": 64,
        "diffuse_bounces": DIFFUSE_BOUNCES,
        "glossy_bounces": 8,
        "transmission_bounces": 12,
        "transparent_max_bounces": 12,
    },
}

RENDER_BASE: dict[str, Any] = {
    "engine": "CYCLES",
    "resolution_x": 1920,
    "resolution_y": 1080,
    "resolution_percentage": 100,
    "use_persistent_data": True,
    "use_file_extension": True,
}

# media_type MUST be set before file_format in Blender 5.x.
IMAGE_SETTINGS: tuple[tuple[str, Any], ...] = (
    ("media_type", "IMAGE"),
    ("file_format", "PNG"),
    ("color_mode", "RGB"),
    ("color_depth", "16"),
)

COLOR_MANAGEMENT: dict[str, str] = {
    "display_device": "sRGB",
    "view_transform": "AgX",
    "look": "AgX - Medium High Contrast",
}


# ---------------------------------------------------------------------------
# PNG verification & file helpers
# ---------------------------------------------------------------------------

def verify_png_file(path: str | Path) -> tuple[bool, int, str]:
    """Verify exact 8-byte PNG magic header (89 50 4E 47 0D 0A 1A 0A) and non-zero size."""
    p = Path(path)
    if not p.is_file():
        return False, 0, "file_missing"
    size = p.stat().st_size
    if size <= len(PNG_MAGIC):
        return False, size, "empty_or_truncated"
    with p.open("rb") as fh:
        header = fh.read(len(PNG_MAGIC))
    if header != PNG_MAGIC:
        return False, size, f"bad_png_magic:{header.hex()}"
    return True, size, "ok"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# R2 client & atomic lease queue (If-None-Match='*' / If-Match=etag)
# ---------------------------------------------------------------------------

def make_r2_client(endpoint: str, access_key: str, secret_key: str):
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=access_key,
        aws_secret_access_key=secret_key,
        region_name="auto",
        config=Config(
            signature_version="s3v4",
            retries={"max_attempts": 5, "mode": "standard"},
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
            s3={"addressing_style": "path"},
        ),
    )


def _err_code(exc: Exception) -> str:
    resp = getattr(exc, "response", None) or {}
    return str(resp.get("Error", {}).get("Code", ""))


def _is_precondition_failure(exc: Exception) -> bool:
    resp = getattr(exc, "response", None) or {}
    status = resp.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return _err_code(exc) in {"PreconditionFailed", "ConditionalRequestConflict", "412", "409"} or status in (409, 412)


def _is_not_found(exc: Exception) -> bool:
    resp = getattr(exc, "response", None) or {}
    status = resp.get("ResponseMetadata", {}).get("HTTPStatusCode")
    return _err_code(exc) in {"NoSuchKey", "NotFound", "404"} or status == 404


def lease_key(ctl_base: str, chunk_id: str) -> str:
    return f"{ctl_base.rstrip('/')}/lease/{chunk_id}.json"


def raw_frame_key(film: str, stage: str, frame: int) -> str:
    return f"raw/{film}/{stage}/f_{int(frame):05d}.png"


def _put_json_cond(s3: Any, bucket: str, key: str, body: dict[str, Any], **cond: str) -> str:
    payload = json.dumps(body, sort_keys=True).encode("utf-8")
    resp = s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=payload,
        ContentType="application/json",
        **cond,
    )
    return str(resp["ETag"])


def read_lease(s3: Any, bucket: str, key: str) -> tuple[dict[str, Any], str] | None:
    try:
        obj = s3.get_object(Bucket=bucket, Key=key)
    except Exception as exc:
        if _is_not_found(exc):
            return None
        raise
    return json.loads(obj["Body"].read().decode("utf-8")), str(obj["ETag"])


def claim_chunk(
    s3: Any,
    bucket: str,
    ctl_base: str,
    chunk_id: str,
    owner: str,
    lease_ttl: int = LEASE_TTL,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Atomically claim a chunk via If-None-Match='*' (fresh) or If-Match=<etag> (expired/released)."""
    now = time.time() if now is None else now
    key = lease_key(ctl_base, chunk_id)
    body = {
        "chunk": chunk_id,
        "owner": owner,
        "state": "claimed",
        "claimed_at": now,
        "expires_at": now + lease_ttl,
    }
    try:
        etag = _put_json_cond(s3, bucket, key, body, IfNoneMatch="*")
        return {"chunk": chunk_id, "key": key, "etag": etag, "owner": owner, "expires_at": body["expires_at"]}
    except Exception as exc:
        if not _is_precondition_failure(exc):
            raise

    current = read_lease(s3, bucket, key)
    if current is None:
        return None
    lease, etag = current
    if lease.get("state") == "done":
        return None
    stale = lease.get("state") == "released" or float(lease.get("expires_at", 0.0)) <= now
    if not stale:
        return None
    try:
        new_etag = _put_json_cond(s3, bucket, key, body, IfMatch=etag)
        return {"chunk": chunk_id, "key": key, "etag": new_etag, "owner": owner, "expires_at": body["expires_at"]}
    except Exception as exc:
        if _is_precondition_failure(exc):
            return None
        raise


def renew_chunk(
    s3: Any,
    bucket: str,
    held: dict[str, Any],
    lease_ttl: int = LEASE_TTL,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Extend a held lease using If-Match=<etag>. Returns None if lease was lost."""
    now = time.time() if now is None else now
    body = {
        "chunk": held["chunk"],
        "owner": held["owner"],
        "state": "claimed",
        "renewed_at": now,
        "expires_at": now + lease_ttl,
    }
    try:
        new_etag = _put_json_cond(s3, bucket, held["key"], body, IfMatch=held["etag"])
    except Exception as exc:
        if _is_precondition_failure(exc):
            return None
        raise
    return {**held, "etag": new_etag, "expires_at": body["expires_at"]}


def complete_chunk(
    s3: Any,
    bucket: str,
    held: dict[str, Any],
    done: bool = True,
    frames_uploaded: list[int] | None = None,
    now: float | None = None,
) -> bool:
    """Mark a held chunk done (or released) using If-Match=<etag>."""
    now = time.time() if now is None else now
    body: dict[str, Any] = {
        "chunk": held["chunk"],
        "owner": held["owner"],
        "state": "done" if done else "released",
        "completed_at": now,
        "expires_at": 0,
    }
    if frames_uploaded is not None:
        body["frames"] = frames_uploaded
    try:
        _put_json_cond(s3, bucket, held["key"], body, IfMatch=held["etag"])
        return True
    except Exception as exc:
        if _is_precondition_failure(exc):
            return False
        raise


def upload_verified_frame(
    s3: Any,
    bucket: str,
    film: str,
    stage: str,
    frame: int,
    local_path: str | Path,
) -> dict[str, Any]:
    """Verify PNG magic header & non-zero size, remove any 0-byte remote placeholder, and upload to raw/."""
    ok, size, reason = verify_png_file(local_path)
    if not ok:
        raise RuntimeError(f"Frame {frame} failed PNG verification ({reason}, bytes={size}): {local_path}")
    key = raw_frame_key(film, stage, frame)
    digest = sha256_file(local_path)
    # Remove 0-byte remote placeholder if present
    try:
        head = s3.head_object(Bucket=bucket, Key=key)
        if int(head.get("ContentLength", 0)) == 0:
            s3.delete_object(Bucket=bucket, Key=key)
    except Exception as exc:
        if not _is_not_found(exc):
            raise
    with Path(local_path).open("rb") as fh:
        data = fh.read()
    s3.put_object(
        Bucket=bucket,
        Key=key,
        Body=data,
        ContentType="image/png",
        Metadata={"sha256": digest, "frame": str(frame)},
    )
    return {"frame": frame, "key": key, "bytes": size, "sha256": digest}


def probe_r2_bandwidth(s3: Any, bucket: str, ctl_base: str, worker_id: str, size_bytes: int = PROBE_BYTES) -> dict[str, Any]:
    """Measure R2 upload throughput with a small probe object and immediately delete it."""
    key = f"{ctl_base.rstrip('/')}/probe/{worker_id}_{uuid.uuid4().hex[:8]}.bin"
    payload = os.urandom(size_bytes)
    t0 = time.monotonic()
    s3.put_object(Bucket=bucket, Key=key, Body=payload, ContentType="application/octet-stream")
    elapsed = max(time.monotonic() - t0, 1e-6)
    s3.delete_object(Bucket=bucket, Key=key)
    mb_s = round((size_bytes / (1024 * 1024)) / elapsed, 2)
    return {"key": key, "bytes": size_bytes, "elapsed_sec": round(elapsed, 4), "mb_per_sec": mb_s}


# ---------------------------------------------------------------------------
# Bundle staging (R2 bundles/<film>/ -> local WORK_DIR) & BLEND_PATH resolution
# ---------------------------------------------------------------------------

def _safe_rel(rel: str) -> str:
    """Reject absolute or parent-escaping object names before they touch the local disk."""
    raw = rel.replace("\\", "/")
    norm = raw.rstrip("/")
    parts = norm.split("/")
    if not norm or raw.startswith("/") or re.match(r"^[A-Za-z]:", norm) or any(p in ("", ".", "..") for p in parts):
        raise RuntimeError(f"Unsafe bundle object path: {rel!r}")
    return norm


def parse_deps_text(text: str) -> list[tuple[str, int, str]]:
    rows = []
    for line in text.splitlines():
        if not line.strip():
            continue
        digest, size, rel = line.split(None, 2)
        rows.append((digest, int(size), rel.strip()))
    return rows


def stage_bundle(s3: Any, bucket: str, prefix: str, work_dir: str | Path) -> dict[str, Any]:
    """Download every object under <prefix>/ into work_dir (size-skip on re-runs) and verify deps.txt."""
    base = prefix.strip("/") + "/"
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    downloaded = skipped = total_bytes = 0
    keys: list[tuple[str, int]] = []
    token = None
    while True:
        kw: dict[str, Any] = {"Bucket": bucket, "Prefix": base}
        if token:
            kw["ContinuationToken"] = token
        page = s3.list_objects_v2(**kw)
        for item in page.get("Contents", []):
            if not item["Key"].endswith("/"):
                keys.append((item["Key"], int(item.get("Size", 0))))
        if not page.get("IsTruncated"):
            break
        token = page.get("NextContinuationToken")
    if not keys:
        raise RuntimeError(f"Bundle prefix s3://{bucket}/{base} is empty; run upload_r2_bundle.py first")

    for key, size in keys:
        dst = root / _safe_rel(key[len(base):])
        total_bytes += size
        if dst.is_file() and dst.stat().st_size == size:
            skipped += 1
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".part")
        body = s3.get_object(Bucket=bucket, Key=key)["Body"]
        with tmp.open("wb") as fh:
            for block in iter(lambda: body.read(1 << 20), b""):
                fh.write(block)
        if tmp.stat().st_size != size:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"Truncated bundle download {key}: {tmp.stat().st_size if tmp.exists() else 0} != {size}")
        os.replace(tmp, dst)
        downloaded += 1

    deps_path = root / "deps.txt"
    if not deps_path.is_file():
        raise RuntimeError(f"Staged bundle has no deps.txt under s3://{bucket}/{base}")
    bad = []
    rows = parse_deps_text(deps_path.read_text(encoding="utf-8"))
    for digest, size, rel in rows:
        p = root / _safe_rel(rel)
        if not p.is_file() or p.stat().st_size != size or sha256_file(p) != digest:
            bad.append(rel)
    if bad:
        raise RuntimeError(f"Staged bundle failed deps.txt verification ({len(bad)} files): {bad[:10]}")
    return {"prefix": base, "work_dir": str(root), "objects": len(keys), "downloaded": downloaded,
            "skipped": skipped, "bytes": total_bytes, "deps_verified": len(rows)}


def resolve_blend_path(blend: str, work_dir: str | Path | None) -> str:
    """Absolute BLEND_PATH wins; a relative one (or none) is resolved inside the staged work_dir."""
    if work_dir is None:
        if not blend:
            raise RuntimeError("--blend (or BLEND_PATH) is required for render loop")
        resolved = Path(blend)  # v6 contract: path is used exactly as supplied
    elif blend and os.path.isabs(blend):
        resolved = Path(blend)
    elif blend:
        resolved = Path(work_dir) / _safe_rel(blend)
    else:
        found = sorted(Path(work_dir).glob("*_cloud_ready.blend"))
        if len(found) != 1:
            raise RuntimeError(f"BLEND_PATH not set and {len(found)} *_cloud_ready.blend files in {work_dir}")
        resolved = found[0]
    if not resolved.is_file():
        raise RuntimeError(f"Blend file not found: {resolved}")
    return str(resolved)


def frame_preset_map(manifest: dict[str, Any]) -> dict[int, str]:
    """render_manifest.json shots[] -> {frame: preset}; unknown presets are rejected up front."""
    out: dict[int, str] = {}
    for shot in manifest.get("shots", []):
        preset = shot.get("preset")
        if preset not in SHOT_PRESETS:
            raise KeyError(f"Shot {shot.get('id')} uses unknown preset {preset!r}")
        for fr in range(int(shot["frame_start"]), int(shot["frame_end"]) + 1):
            if fr in out:
                raise ValueError(f"Frame {fr} is covered by two shots in render_manifest.json")
            out[fr] = preset
    return out


# ---------------------------------------------------------------------------
# Host nvidia-smi & Blender probe / render loop
# ---------------------------------------------------------------------------

def parse_driver_version(text: str) -> tuple[int, int]:
    m = re.search(r"(\d+)\.(\d+)", text.strip())
    if not m:
        return (0, 0)
    return (int(m.group(1)), int(m.group(2)))


def probe_nvidia_smi(runner=None) -> dict[str, Any]:
    """Query nvidia-smi and assert NVIDIA GPU presence + driver >= 570.26."""
    if runner is None:
        smi = shutil.which("nvidia-smi")
        if not smi:
            raise RuntimeError("nvidia-smi not found on PATH")
        cmd = [
            smi,
            "--query-gpu=index,name,driver_version,memory.total",
            "--format=csv,noheader,nounits",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=True)
        raw = proc.stdout
    else:
        raw = runner()

    gpus = []
    for line in raw.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        drv = parse_driver_version(parts[2])
        gpus.append({
            "index": int(parts[0]),
            "name": parts[1],
            "driver_version": parts[2],
            "driver_tuple": drv,
            "vram_mb": int(float(parts[3])),
        })
    if not gpus:
        raise RuntimeError("nvidia-smi returned zero GPUs")
    if gpus[0]["driver_tuple"] < MIN_DRIVER:
        raise RuntimeError(
            f"NVIDIA driver {gpus[0]['driver_version']} < {MIN_DRIVER[0]}.{MIN_DRIVER[1]} required for Blender 5.3.1"
        )
    return {"gpu_count": len(gpus), "primary": gpus[0], "gpus": gpus}


def _find_bundled_oidn(blender_binary: str | None = None) -> list[str]:
    roots = []
    if blender_binary:
        roots.append(str(Path(blender_binary).resolve().parent))
    roots.append("/opt/blender")
    found: list[str] = []
    for root in roots:
        if os.path.isdir(root):
            found.extend(glob.glob(os.path.join(root, "**", "*OpenImageDenoise*"), recursive=True))
    return sorted(set(found))


def _audit_missing_paths(bpy: Any) -> list[str]:
    """Audit external paths via bpy.data.file_path_foreach with fallback to bpy.utils.blend_paths."""
    missing: list[str] = []
    if hasattr(bpy.data, "file_path_foreach"):
        def _cb(fp: Any) -> None:
            raw = getattr(fp, "filepath", None) or (str(fp) if isinstance(fp, str) else "")
            if not raw:
                return
            resolved = bpy.path.abspath(raw)
            if resolved and not os.path.exists(resolved):
                missing.append(raw)
        try:
            bpy.data.file_path_foreach(_cb)
            return sorted(set(missing))
        except Exception:
            pass
    for raw in bpy.utils.blend_paths(absolute=True, packed=False):
        if raw and not os.path.exists(raw):
            missing.append(raw)
    return sorted(set(missing))


def configure_blender_cycles(bpy: Any, scene: Any, preset: str | None = None) -> dict[str, Any]:
    """Enforce Cycles OPTIX GPU + OIDN 2.5 GPU + fixed seed + 16-bit RGB PNG AgX Medium High Contrast."""
    if tuple(bpy.app.version) < MIN_BLENDER:
        raise RuntimeError(f"Blender {bpy.app.version_string} < {MIN_BLENDER}")

    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    optix = [d for d in prefs.devices if d.type == "OPTIX"]
    if not optix:
        raise RuntimeError("No Cycles OPTIX GPU device detected (CPU fallback forbidden)")
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    if any(d.use for d in prefs.devices if d.type == "CPU"):
        raise RuntimeError("CPU device still enabled after OPTIX selection")
    if len(optix) > 1:
        raise RuntimeError(f"Expected 1 GPU per Blender process, saw {len(optix)} OPTIX devices")

    r, cy = scene.render, scene.cycles
    for k, v in RENDER_BASE.items():
        if not hasattr(r, k):
            raise AttributeError(f"scene.render missing '{k}'")
        setattr(r, k, v)

    cycles_cfg = dict(CYCLES_BASE)
    if preset:
        if preset not in SHOT_PRESETS:
            raise KeyError(f"Unknown preset '{preset}'")
        cycles_cfg.update(SHOT_PRESETS[preset])
    for k, v in cycles_cfg.items():
        if not hasattr(cy, k):
            raise AttributeError(f"scene.cycles missing '{k}'")
        setattr(cy, k, v)

    if cy.denoising_use_gpu is not True:
        raise RuntimeError("scene.cycles.denoising_use_gpu failed to stick as True")

    im = r.image_settings
    for k, v in IMAGE_SETTINGS:
        if not hasattr(im, k):
            raise AttributeError(f"image_settings missing '{k}'")
        setattr(im, k, v)

    scene.display_settings.display_device = COLOR_MANAGEMENT["display_device"]
    scene.view_settings.view_transform = COLOR_MANAGEMENT["view_transform"]
    scene.view_settings.look = COLOR_MANAGEMENT["look"]

    return {
        "blender": bpy.app.version_string,
        "optix_devices": [d.name for d in optix],
        "denoising_use_gpu": bool(cy.denoising_use_gpu),
        "preset": preset or "DEFAULT",
    }


def run_blender_probe(blend_path: str | None) -> int:
    """Inside-Blender probe mode (--blender-probe)."""
    import bpy  # type: ignore

    info = configure_blender_cycles(bpy, bpy.context.scene)
    oidn_libs = _find_bundled_oidn(bpy.app.binary_path)
    if not oidn_libs:
        raise RuntimeError("Bundled OIDN 2.5 library not found in Blender installation")
    missing_paths = _audit_missing_paths(bpy) if blend_path else []
    if missing_paths:
        raise RuntimeError(f"Missing external paths in {blend_path}: {missing_paths[:10]}")
    report = {
        "status": "ok",
        **info,
        "oidn_libs": [os.path.basename(p) for p in oidn_libs[:4]],
        "missing_paths": missing_paths,
    }
    print(json.dumps(report, sort_keys=True), flush=True)
    return 0


def run_blender_worker_loop(args: argparse.Namespace) -> int:
    """Inside-Blender long-lived loop: 1 GPU = 1 Blender process, persistent data, R2 atomic leases."""
    import bpy  # type: ignore

    scene = bpy.context.scene
    presets_by_frame: dict[int, str] = {}
    if args.manifest:
        with open(args.manifest, encoding="utf-8") as fh:
            presets_by_frame = frame_preset_map(json.load(fh))
        print(f"[worker] per-shot presets from {args.manifest}: {len(presets_by_frame)} frames", flush=True)
    active_preset = args.preset
    configure_blender_cycles(bpy, scene, preset=active_preset)

    missing_paths = _audit_missing_paths(bpy)
    if missing_paths:
        raise RuntimeError(f"Aborting render: missing external paths: {missing_paths[:10]}")

    s3 = make_r2_client(
        os.environ["R2_ENDPOINT"],
        os.environ["R2_ACCESS_KEY_ID"],
        os.environ["R2_SECRET_ACCESS_KEY"],
    )
    bucket = os.environ["R2_BUCKET"]
    ctl_base = f"ctl/{args.film}/{args.stage}"
    queue_obj = s3.get_object(Bucket=bucket, Key=f"{ctl_base}/queue.json")
    queue = json.loads(queue_obj["Body"].read().decode("utf-8"))
    chunks: list[dict[str, Any]] = queue.get("chunks", [])
    worker_id = args.worker_id or f"{socket.gethostname()}-{uuid.uuid4().hex[:6]}"
    out_dir = Path(args.scratch)
    out_dir.mkdir(parents=True, exist_ok=True)

    while True:
        claimed = None
        claimed_chunk = None
        for ch in chunks:
            cid = ch["id"]
            held = claim_chunk(s3, bucket, ctl_base, cid, owner=worker_id, lease_ttl=args.lease_ttl)
            if held is not None:
                claimed = held
                claimed_chunk = ch
                break
        if claimed is None or claimed_chunk is None:
            # Check if any non-done chunks remain (still held by other workers)
            pending = False
            for ch in chunks:
                st = read_lease(s3, bucket, lease_key(ctl_base, ch["id"]))
                if st is None or st[0].get("state") != "done":
                    pending = True
                    break
            if not pending:
                print(f"[worker] Queue drained ({len(chunks)} chunks done).", flush=True)
                return 0
            time.sleep(random.uniform(*JITTER_RANGE))
            continue

        frames = claimed_chunk.get("frames", [])
        uploaded: list[int] = []
        lost = False
        last_renew = time.monotonic()

        for frame in frames:
            if time.monotonic() - last_renew >= max(60.0, args.lease_ttl / 3.0):
                renewed = renew_chunk(s3, bucket, claimed, lease_ttl=args.lease_ttl)
                if renewed is None:
                    lost = True
                    break
                claimed = renewed
                last_renew = time.monotonic()

            wanted = presets_by_frame.get(int(frame), args.preset)
            if wanted != active_preset:
                configure_blender_cycles(bpy, scene, preset=wanted)
                active_preset = wanted
            frame_file = out_dir / f"f_{int(frame):05d}.png"
            scene.frame_set(int(frame))
            scene.render.filepath = str(frame_file)
            bpy.ops.render.render(write_still=True)

            upload_verified_frame(s3, bucket, args.film, args.stage, int(frame), frame_file)
            uploaded.append(int(frame))
            frame_file.unlink(missing_ok=True)

        if not lost:
            complete_chunk(s3, bucket, claimed, done=True, frames_uploaded=uploaded)
        time.sleep(random.uniform(*JITTER_RANGE))


# ---------------------------------------------------------------------------
# Offline --dry-run --no-live self-test (in-memory conditional R2 mock)
# ---------------------------------------------------------------------------

class _MockClientError(Exception):
    def __init__(self, code: str, status: int):
        super().__init__(f"{code} ({status})")
        self.response = {"Error": {"Code": code}, "ResponseMetadata": {"HTTPStatusCode": status}}


class _MockBody:
    def __init__(self, data: bytes):
        self._data = data
        self._pos = 0

    def read(self, amt: int | None = None) -> bytes:
        end = len(self._data) if amt is None else self._pos + amt
        out = self._data[self._pos:end]
        self._pos += len(out)
        return out


class _MockR2:
    """In-memory S3 mock enforcing real IfNoneMatch='*' and IfMatch=<etag> preconditions."""

    def __init__(self):
        self.objects: dict[str, dict[str, Any]] = {}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **kwargs: Any) -> dict[str, Any]:
        existing = self.objects.get(Key)
        if kwargs.get("IfNoneMatch") == "*" and existing is not None:
            raise _MockClientError("PreconditionFailed", 412)
        if "IfMatch" in kwargs:
            if existing is None or existing["etag"] != kwargs["IfMatch"]:
                raise _MockClientError("PreconditionFailed", 412)
        etag = f'"{hashlib.md5(Body + str(time.monotonic_ns()).encode()).hexdigest()}"'
        self.objects[Key] = {"body": Body, "etag": etag, "meta": kwargs.get("Metadata", {})}
        return {"ETag": etag}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        obj = self.objects.get(Key)
        if obj is None:
            raise _MockClientError("NoSuchKey", 404)
        return {"Body": _MockBody(obj["body"]), "ETag": obj["etag"]}

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        obj = self.objects.get(Key)
        if obj is None:
            raise _MockClientError("NotFound", 404)
        return {"ContentLength": len(obj["body"]), "ETag": obj["etag"], "Metadata": obj["meta"]}

    def delete_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        self.objects.pop(Key, None)
        return {}

    def list_objects_v2(self, *, Bucket: str, Prefix: str, ContinuationToken: str | None = None,
                        MaxKeys: int = 2) -> dict[str, Any]:
        """Paginates with a tiny page size so the self-test exercises continuation tokens."""
        keys = sorted(k for k in self.objects if k.startswith(Prefix))
        start = int(ContinuationToken or 0)
        page = keys[start:start + MaxKeys]
        more = start + MaxKeys < len(keys)
        out: dict[str, Any] = {"Contents": [{"Key": k, "Size": len(self.objects[k]["body"])} for k in page],
                               "IsTruncated": more}
        if more:
            out["NextContinuationToken"] = str(start + MaxKeys)
        return out


def run_selftest() -> int:
    """Zero-spend local self-test covering probe parsing, atomic leases, and PNG header gate."""
    # 1. nvidia-smi parser & driver >= 570.26 check
    smi = probe_nvidia_smi(runner=lambda: "0, NVIDIA GeForce RTX 4090, 570.86, 24564\n")
    assert smi["primary"]["vram_mb"] >= 24000

    # 2. Atomic R2 lease claim / conflict / renew / takeover / complete
    mock_s3 = _MockR2()
    ctl_base = "ctl/rep_fuse_box_v6/stage1"
    t0 = 1000.0
    h1 = claim_chunk(mock_s3, "bkt", ctl_base, "s1_0001", owner="w1", lease_ttl=LEASE_TTL, now=t0)
    assert h1 is not None
    assert claim_chunk(mock_s3, "bkt", ctl_base, "s1_0001", owner="w2", lease_ttl=LEASE_TTL, now=t0 + 10) is None
    h1_ren = renew_chunk(mock_s3, "bkt", h1, lease_ttl=LEASE_TTL, now=t0 + 300)
    assert h1_ren is not None and h1_ren["etag"] != h1["etag"]
    # Stale takeover after expiry
    h2 = claim_chunk(mock_s3, "bkt", ctl_base, "s1_0001", owner="w2", lease_ttl=LEASE_TTL, now=t0 + 300 + LEASE_TTL + 1)
    assert h2 is not None and h2["owner"] == "w2"
    # Old holder cannot complete after losing lease
    assert complete_chunk(mock_s3, "bkt", h1_ren, done=True, now=t0 + 1300) is False
    assert complete_chunk(mock_s3, "bkt", h2, done=True, frames_uploaded=list(range(1, 11)), now=t0 + 1301) is True
    # Done chunk cannot be reclaimed
    assert claim_chunk(mock_s3, "bkt", ctl_base, "s1_0001", owner="w3", lease_ttl=LEASE_TTL, now=t0 + 5000) is None

    # 3. PNG magic verification & immediate raw/ upload (including 0-byte placeholder cleanup)
    with tempfile.TemporaryDirectory() as td:
        good_png = Path(td) / "f_00001.png"
        good_png.write_bytes(PNG_MAGIC + b"\x00\x00\x00\rIHDRfake-png-payload")
        bad_png = Path(td) / "bad.png"
        bad_png.write_bytes(b"NOT_A_PNG_HEADER")
        assert verify_png_file(good_png)[0] is True
        assert verify_png_file(bad_png)[0] is False
        # Seed a 0-byte placeholder and verify upload replaces it
        raw_key = raw_frame_key("rep_fuse_box_v6", "stage1", 1)
        mock_s3.put_object(Bucket="bkt", Key=raw_key, Body=b"")
        up = upload_verified_frame(mock_s3, "bkt", "rep_fuse_box_v6", "stage1", 1, good_png)
        assert up["bytes"] > len(PNG_MAGIC) and mock_s3.head_object(Bucket="bkt", Key=raw_key)["ContentLength"] == up["bytes"]

    # 4. R2 bandwidth probe against mock
    bw = probe_r2_bandwidth(mock_s3, "bkt", ctl_base, "selftest", size_bytes=65536)
    assert bw["bytes"] == 65536 and bw["key"] not in mock_s3.objects

    # 5. v7 bundle staging: BUNDLE_PREFIX download, deps.txt verify, BLEND_PATH resolve, per-shot presets
    prefix = "bundles/rep_fuse_box_v7_slice"
    tex = b"\x89PNG\r\n\x1a\nfake-texture"
    blend_bytes = b"BLENDER-v503" + b"\x00" * 64
    deps = f"{hashlib.sha256(tex).hexdigest()}  {len(tex)}  textures/a.png\n" \
           f"{hashlib.sha256(blend_bytes).hexdigest()}  {len(blend_bytes)}  rep_fuse_box_v7_slice_cloud_ready.blend\n"
    manifest = {"shots": [{"id": "S01", "frame_start": 1, "frame_end": 90, "preset": "T1_WIDE"},
                          {"id": "S02", "frame_start": 91, "frame_end": 900, "preset": "T3_MACRO_CHROME_GLASS"}]}
    for rel, body in (("textures/a.png", tex), ("rep_fuse_box_v7_slice_cloud_ready.blend", blend_bytes),
                      ("deps.txt", deps.encode()), ("render_manifest.json", json.dumps(manifest).encode())):
        mock_s3.put_object(Bucket="bkt", Key=f"{prefix}/{rel}", Body=body)
    with tempfile.TemporaryDirectory() as td:
        st = stage_bundle(mock_s3, "bkt", prefix, td)
        assert st["objects"] == 4 and st["downloaded"] == 4 and st["deps_verified"] == 2
        again = stage_bundle(mock_s3, "bkt", prefix + "/", td)
        assert again["downloaded"] == 0 and again["skipped"] == 4
        auto = resolve_blend_path("", td)
        assert auto.endswith("rep_fuse_box_v7_slice_cloud_ready.blend")
        assert resolve_blend_path("rep_fuse_box_v7_slice_cloud_ready.blend", td) == auto
        presets = frame_preset_map(json.loads((Path(td) / "render_manifest.json").read_text(encoding="utf-8")))
        assert len(presets) == 900 and presets[1] == "T1_WIDE" and presets[900] == "T3_MACRO_CHROME_GLASS"
        for bad in ("../evil.blend", "/etc/passwd", "C:/x.blend", "a/../../b"):
            try:
                _safe_rel(bad)
            except RuntimeError:
                continue
            raise AssertionError(f"unsafe path accepted: {bad}")
        # Tampered texture must fail the deps.txt gate
        (Path(td) / "textures" / "a.png").write_bytes(tex[:-1] + b"X")
        try:
            stage_bundle(mock_s3, "bkt", prefix, td)
            raise AssertionError("tampered bundle passed deps.txt verification")
        except RuntimeError as exc:
            assert "deps.txt verification" in str(exc)
    try:
        stage_bundle(mock_s3, "bkt", "bundles/absent_film", tempfile.gettempdir())
        raise AssertionError("empty bundle prefix accepted")
    except RuntimeError as exc:
        assert "is empty" in str(exc)
    # v6 contract: without BUNDLE_PREFIX an absent BLEND_PATH still aborts the render loop
    try:
        resolve_blend_path("", None)
        raise AssertionError("missing BLEND_PATH accepted without bundle")
    except RuntimeError:
        pass

    print(json.dumps({
        "status": "ok",
        "mode": "dry-run-no-live",
        "lease_ttl_sec": LEASE_TTL,
        "chunk_frames": CHUNK_FRAMES,
        "png_magic_hex": PNG_MAGIC.hex(),
        "cycles_denoising_use_gpu": CYCLES_BASE["denoising_use_gpu"],
        "color_management": COLOR_MANAGEMENT,
        "bundle_staging": "ok",
    }, sort_keys=True))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="STRODOX Blender 5.3.1 OptiX Cloud Worker")
    ap.add_argument("--probe", action="store_true", help="Run startup nvidia-smi + Blender OPTIX/OIDN + R2 bandwidth probe")
    ap.add_argument("--blender-probe", action="store_true", help="Internal: run inside Blender for OPTIX/OIDN/path probe")
    ap.add_argument("--blender-loop", action="store_true", help="Internal: run inside Blender for long-lived chunk loop")
    ap.add_argument("--blend", default=os.environ.get("BLEND_PATH", ""),
                    help="Path to .blend file (relative paths resolve inside --work-dir when --bundle-prefix is set)")
    ap.add_argument("--bundle-prefix", default=os.environ.get("BUNDLE_PREFIX", ""),
                    help="R2 prefix staged into --work-dir before Blender starts (e.g. bundles/rep_fuse_box_v7_slice)")
    ap.add_argument("--work-dir", default=os.environ.get("WORK_DIR", "/work/bundle"),
                    help="Local directory for the staged bundle")
    ap.add_argument("--manifest", default=os.environ.get("RENDER_MANIFEST", ""),
                    help="render_manifest.json with per-shot presets (auto-detected in a staged bundle)")
    ap.add_argument("--film", default=os.environ.get("FILM", "rep_fuse_box_v6"))
    ap.add_argument("--stage", default=os.environ.get("STAGE", "stage1"))
    ap.add_argument("--preset", default=os.environ.get("PRESET", "T2_MEDIUM"), choices=tuple(SHOT_PRESETS))
    ap.add_argument("--worker-id", default=os.environ.get("WORKER_ID", ""))
    ap.add_argument("--scratch", default=os.environ.get("SCRATCH_DIR", "/work/scratch"))
    ap.add_argument("--lease-ttl", type=int, default=int(os.environ.get("LEASE_TTL", str(LEASE_TTL))))
    ap.add_argument("--gpu-index", default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    ap.add_argument("--dry-run", action="store_true", help="Run local self-test without live GPU/R2")
    ap.add_argument("--no-live", action="store_true", help="Forbid any live network or GPU calls")
    return ap


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else argv
    if "--" in raw_argv:
        raw_argv = raw_argv[raw_argv.index("--") + 1:]
    args = _build_parser().parse_args(raw_argv)

    if args.dry_run or args.no_live:
        return run_selftest()
    if args.blender_probe:
        return run_blender_probe(args.blend or None)
    if args.blender_loop:
        return run_blender_worker_loop(args)

    # Host supervisor entrypoint: 1 GPU = 1 Blender process
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_index).split(",")[0].strip() or "0"
    smi = probe_nvidia_smi()
    print(f"[worker] GPU probe OK: {smi['primary']['name']} driver={smi['primary']['driver_version']}", flush=True)

    s3 = make_r2_client(
        os.environ["R2_ENDPOINT"],
        os.environ["R2_ACCESS_KEY_ID"],
        os.environ["R2_SECRET_ACCESS_KEY"],
    )
    run_cwd = None
    if args.bundle_prefix:
        staged = stage_bundle(s3, os.environ["R2_BUCKET"], args.bundle_prefix, args.work_dir)
        print(f"[worker] Bundle staged: {json.dumps(staged, sort_keys=True)}", flush=True)
        args.blend = resolve_blend_path(args.blend, args.work_dir)
        auto_manifest = Path(args.work_dir) / "render_manifest.json"
        if not args.manifest and auto_manifest.is_file():
            args.manifest = str(auto_manifest)
        run_cwd = args.work_dir
        print(f"[worker] BLEND_PATH resolved: {args.blend}", flush=True)

    probe_cmd = [
        "blender", "-b", "--factory-startup", "--python-exit-code", "1",
        "--python", str(Path(__file__).resolve()), "--", "--blender-probe",
    ]
    if args.blend:
        probe_cmd[2:2] = [args.blend]
    subprocess.run(probe_cmd, env=env, check=True, cwd=run_cwd)

    bw = probe_r2_bandwidth(s3, os.environ["R2_BUCKET"], f"ctl/{args.film}/{args.stage}", args.worker_id or socket.gethostname())
    print(f"[worker] R2 bandwidth probe OK: {bw['mb_per_sec']} MB/s", flush=True)
    if args.probe:
        return 0

    if not args.blend:
        raise RuntimeError("--blend (or BLEND_PATH) is required for render loop")
    loop_cmd = [
        "blender", "-b", args.blend, "--factory-startup", "--python-exit-code", "1",
        "-t", os.environ.get("BLENDER_THREADS", "4"),
        "--python", str(Path(__file__).resolve()), "--",
        "--blender-loop",
        "--film", args.film,
        "--stage", args.stage,
        "--preset", args.preset,
        "--scratch", args.scratch,
        "--lease-ttl", str(args.lease_ttl),
    ]
    if args.worker_id:
        loop_cmd.extend(["--worker-id", args.worker_id])
    if args.manifest:
        loop_cmd.extend(["--manifest", args.manifest])
    return subprocess.run(loop_cmd, env=env, check=False, cwd=run_cwd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
