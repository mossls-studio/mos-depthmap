#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (C) 2026 MOSSLS

"""Protocol + ONNX AI depth + multi-frame `input_at` deflicker test for `effectcraft-helper-mos-depthmap`."""

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

MAGIC = "@ec-helper "
REPO = Path(__file__).resolve().parents[1]
BIN = REPO / "dist" / "effectcraft-helper-mos-depthmap"


def send(proc, obj):
    proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
    proc.stdin.flush()


def recv(proc):
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("helper exited unexpectedly")
        text = line.decode("utf-8", errors="replace").strip()
        if text.startswith(MAGIC):
            return json.loads(text[len(MAGIC) :])


def make_scene_frame(w: int, h: int, gain: float) -> bytes:
    """Synthetic portrait/subject scene with foreground circle over graded background."""
    out = bytearray(w * h * 16)
    cx, cy = w * 0.5, h * 0.52
    rad = min(w, h) * 0.24
    for y in range(h):
        bg = (0.12 + 0.55 * (y / max(1, h - 1))) * gain
        for x in range(w):
            dx = x - cx
            dy = y - cy
            d2 = (dx * dx + dy * dy) / (rad * rad)
            if d2 < 1.0:
                nz = math.sqrt(max(0.0, 1.0 - d2))
                r = min(1.0, (0.35 + 0.58 * nz) * gain)
                g = min(1.0, (0.28 + 0.50 * nz) * gain)
                b = min(1.0, (0.22 + 0.42 * nz) * gain)
            else:
                r = min(1.0, bg * 0.72)
                g = min(1.0, bg * 0.85)
                b = min(1.0, bg * 1.10)
            struct.pack_into("<ffff", out, (y * w + x) * 16, r, g, b, 1.0)
    return bytes(out)


def render_with_mock_host(proc, frames_file, frame_bytes_by_idx, target_idx, w, h, flat, texts=None, fps=30.0):
    if texts is None:
        texts = [""]
    n_frames = len(frame_bytes_by_idx)
    frame_size = w * h * 4 * 4
    frames_file.seek(0)
    frames_file.truncate(0)
    frames_file.write(frame_bytes_by_idx[target_idx])
    frames_file.flush()

    offsets = {target_idx: 0}
    next_off = frame_size

    send(
        proc,
        {
            "op": "render",
            "effect": "mos.depthmap",
            "instance": 1,
            "time": target_idx / fps,
            "frame": {"offset": 0, "width": w, "height": h, "origin": [0.0, 0.0], "scale": 1.0},
            "layer_size": [float(w), float(h)],
            "flat": flat,
            "texts": texts,
            "frame_rate": fps,
            "frame_range": [0.0, (n_frames - 1) / fps],
        },
    )

    input_at_count = 0
    while True:
        msg = recv(proc)
        op = msg.get("op")
        if op == "input_at":
            input_at_count += 1
            t = msg["time"]
            idx = max(0, min(n_frames - 1, int(round(t * fps))))
            if idx not in offsets:
                frames_file.seek(next_off)
                frames_file.write(frame_bytes_by_idx[idx])
                frames_file.flush()
                offsets[idx] = next_off
                next_off += frame_size
            send(
                proc,
                {
                    "op": "image",
                    "image": {
                        "offset": offsets[idx],
                        "width": w,
                        "height": h,
                        "origin": [0.0, 0.0],
                        "scale": 1.0,
                    },
                },
            )
        elif op == "done":
            break
        elif op == "error":
            raise RuntimeError(f"helper render error: {msg}")
        else:
            raise RuntimeError(f"unexpected helper op: {msg}")

    frames_file.seek(0)
    raw = frames_file.read(frame_size)
    vals = struct.unpack(f"<{w * h * 4}f", raw)
    return vals, input_at_count


def luma_stats(rgba):
    ls = rgba[0::4]
    finite_ok = all(math.isfinite(v) for v in ls)
    mean = sum(ls) / len(ls)
    var = sum((v - mean) ** 2 for v in ls) / len(ls)
    return finite_ok, min(ls), max(ls), mean, math.sqrt(var)


def temporal_std(frames_rgba):
    n_pix = len(frames_rgba[0]) // 4
    n_f = len(frames_rgba)
    total = 0.0
    for i in range(n_pix):
        idx = i * 4
        m = sum(f[idx] for f in frames_rgba) / n_f
        v = sum((f[idx] - m) ** 2 for f in frames_rgba) / n_f
        total += math.sqrt(v)
    return total / n_pix


def main():
    if not BIN.is_file():
        raise SystemExit(f"missing binary: {BIN}")

    w, h = 160, 120
    # 5 frames with alternating exposure flicker to induce frame-to-frame depth jitter.
    gains = [0.82, 1.18, 0.80, 1.20, 0.84]
    frames = [make_scene_frame(w, h, g) for g in gains]

    with tempfile.NamedTemporaryFile(prefix="mos_depthmap_test_", suffix=".bin") as tf:
        proc = subprocess.Popen(
            [str(BIN)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=os.environ.copy(),
        )
        try:
            send(proc, {"op": "hello", "version": 1, "frames": tf.name})
            hello = recv(proc)
            assert hello["op"] == "hello", hello
            print(f"hello ok: name={hello['name']} version={hello['helper_version']}")

            send(proc, {"op": "describe"})
            desc = recv(proc)
            assert desc["op"] == "effects" and not desc["errors"], desc
            manifest = desc["effects"][0]["manifest"]
            assert manifest["id"] == "mos.depthmap", manifest["id"]
            assert manifest["category"] in ("MOS 视效", "MOS VFX"), manifest["category"]
            print(f"describe ok: id={manifest['id']} category={manifest['category']} params={len(manifest['params'])}")

            send(proc, {"op": "ping"})
            assert recv(proc)["op"] == "pong"

            # Flat layout (15 f64s):
            # 0: backend (0=AI Small, 1=AI Base, 2=builtin), 1: deflicker_enable, 2: mode (1=global+motion),
            # 3: window (2), 4: strength % (100), 5: motion_thresh (0.45), 6: edge_refine % (0),
            # 7: smooth (0), 8: far_clip (0), 9: near_clip (1), 10: gamma (1),
            # 11: invert (0), 12: output_mode (0=gray), 13: preserve_alpha (1), 14: mix % (100)
            for label, backend_id in [("AI Small", 0), ("AI Base", 1)]:
                flat_off = [backend_id, 0, 1, 2, 100, 0.45, 0, 0, 0, 1, 1, 0, 0, 1, 100]
                flat_on = [backend_id, 1, 1, 2, 100, 0.45, 0, 0, 0, 1, 1, 0, 0, 1, 100]

                t0 = time.monotonic()
                off_frames = []
                for i in range(len(frames)):
                    out, n_req = render_with_mock_host(proc, tf, frames, i, w, h, flat_off)
                    assert n_req == 0, f"{label}: expected 0 input_at when disabled, got {n_req}"
                    ok, mn, mx, mean, std = luma_stats(out)
                    assert ok and (mx - mn) > 0.1, (label, ok, mn, mx, mean, std)
                    off_frames.append(out)
                t1 = time.monotonic()

                on_frames = []
                req_counts = []
                for i in range(len(frames)):
                    out, n_req = render_with_mock_host(proc, tf, frames, i, w, h, flat_on)
                    req_counts.append(n_req)
                    ok, mn, mx, mean, std = luma_stats(out)
                    assert ok and (mx - mn) > 0.1, (label, ok, mn, mx, mean, std)
                    on_frames.append(out)
                t2 = time.monotonic()

                tstd_off = temporal_std(off_frames)
                tstd_on = temporal_std(on_frames)
                print(
                    f"{label} 5-frame test: off={t1-t0:.2f}s (tstd={tstd_off:.5f}), "
                    f"on={t2-t1:.2f}s (LRU warm, tstd={tstd_on:.5f}, input_at={req_counts})"
                )
                assert all(c > 0 for c in req_counts), req_counts
                assert tstd_on < tstd_off, f"{label}: expected deflicker to reduce temporal jitter: off={tstd_off}, on={tstd_on}"

            # Turbo false-color check
            flat_turbo = [0, 0, 1, 2, 100, 0.45, 0, 0, 0, 1, 1, 0, 1, 1, 100]
            turbo_out, _ = render_with_mock_host(proc, tf, frames, 0, w, h, flat_turbo)
            assert any(abs(turbo_out[i] - turbo_out[i + 1]) > 0.05 for i in range(0, len(turbo_out), 16))
            print("turbo false-color ok")

            send(proc, {"op": "shutdown"})
            proc.wait(timeout=5)
            print("ALL TESTS PASSED")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)


if __name__ == "__main__":
    main()
