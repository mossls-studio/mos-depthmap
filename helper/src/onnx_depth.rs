// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 MOSSLS

//! Zero-dependency Rust client for the resident `mos_depth_worker.py` ONNX backend
//! running Depth Anything V2 Small (Apache-2.0), with a 16-entry LRU frame cache so
//! sequential video renders with temporal deflickering reuse neighbor depth inferences.

use std::collections::hash_map::DefaultHasher;
use std::collections::VecDeque;
use std::hash::{Hash, Hasher};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Mutex, OnceLock};

const MAGIC: &[u8; 4] = b"MDP1";
const MODEL_SMALL: &str = "depth_anything_v2_small.onnx";
const MODEL_BASE: &str = "depth_anything_v2_base.onnx";
const WORKER_FILENAME: &str = "mos_depth_worker.py";
const MAX_INFER_SIDE: usize = 518;
const LRU_CAPACITY: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelVariant {
    Small,
    Base,
}

struct Worker {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

struct CacheEntry {
    hash: u64,
    w: usize,
    h: usize,
    model_path: PathBuf,
    depth: Vec<f32>,
}

struct LruCache {
    cap: usize,
    entries: VecDeque<CacheEntry>,
}

impl LruCache {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            entries: VecDeque::with_capacity(cap.max(1)),
        }
    }

    fn get(&mut self, hash: u64, w: usize, h: usize, model_path: &Path) -> Option<Vec<f32>> {
        let pos = self
            .entries
            .iter()
            .position(|e| e.hash == hash && e.w == w && e.h == h && e.model_path == model_path)?;
        let entry = self.entries.remove(pos)?;
        let cloned = entry.depth.clone();
        self.entries.push_back(entry);
        Some(cloned)
    }

    fn put(&mut self, hash: u64, w: usize, h: usize, model_path: PathBuf, depth: Vec<f32>) {
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.hash == hash && e.w == w && e.h == h && e.model_path == model_path)
        {
            self.entries.remove(pos);
        }
        while self.entries.len() >= self.cap {
            self.entries.pop_front();
        }
        self.entries.push_back(CacheEntry {
            hash,
            w,
            h,
            model_path,
            depth,
        });
    }
}

fn worker_slot() -> &'static Mutex<Option<Worker>> {
    static W: OnceLock<Mutex<Option<Worker>>> = OnceLock::new();
    W.get_or_init(|| Mutex::new(None))
}

fn cache_slot() -> &'static Mutex<LruCache> {
    static C: OnceLock<Mutex<LruCache>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(LruCache::new(LRU_CAPACITY)))
}

fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok()?.parent().map(Path::to_path_buf)
}

fn find_named_model(filename: &str, env_var: &str) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(env_p) = std::env::var(env_var) {
        if !env_p.trim().is_empty() {
            candidates.push(PathBuf::from(env_p.trim()));
        }
    }
    if let Some(dir) = exe_dir() {
        candidates.push(dir.join("..").join("models").join(filename));
        candidates.push(dir.join("models").join(filename));
    }
    if let Ok(st) = std::env::var("EFFECTCRAFT_HELPER_STATE_DIR") {
        candidates.push(PathBuf::from(st).join("models").join(filename));
    }
    candidates.push(
        PathBuf::from(
            "/run/media/koggua/43B58C294509EAD9/ruanjian/EffectCraft/EffectCraftData/models",
        )
        .join(filename),
    );
    candidates.push(
        PathBuf::from(
            "/run/media/koggua/43B58C294509EAD9/mossls/mos/vfx/mos_光影重构/models",
        )
        .join(filename),
    );
    candidates.into_iter().find(|p| p.is_file())
}

/// Resolve the ONNX model file path for the requested variant.
/// - If `explicit` is non-empty, return it only when it exists on disk (no silent swap).
/// - If `explicit` is empty, auto-discover the requested variant and gracefully fall back
///   to the other installed Depth Anything V2 model if only one is present.
pub fn resolve_model_path(explicit: &str, variant: ModelVariant) -> Option<PathBuf> {
    let trimmed = explicit.trim();
    if !trimmed.is_empty() {
        let p = PathBuf::from(trimmed);
        return p.is_file().then_some(p);
    }
    match variant {
        ModelVariant::Base => find_named_model(MODEL_BASE, "MOS_DEPTH_MODEL_BASE")
            .or_else(|| find_named_model(MODEL_SMALL, "MOS_DEPTH_MODEL")),
        ModelVariant::Small => find_named_model(MODEL_SMALL, "MOS_DEPTH_MODEL")
            .or_else(|| find_named_model(MODEL_BASE, "MOS_DEPTH_MODEL_BASE")),
    }
}

fn resolve_worker_script(model_path: &Path) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(parent) = model_path.parent() {
        candidates.push(parent.join(WORKER_FILENAME));
    }
    if let Some(dir) = exe_dir() {
        candidates.push(dir.join("..").join("models").join(WORKER_FILENAME));
        candidates.push(dir.join("models").join(WORKER_FILENAME));
    }
    candidates.push(
        PathBuf::from(
            "/run/media/koggua/43B58C294509EAD9/ruanjian/EffectCraft/EffectCraftData/models",
        )
        .join(WORKER_FILENAME),
    );
    candidates.push(
        PathBuf::from(
            "/run/media/koggua/43B58C294509EAD9/mossls/mos/vfx/mos_光影重构/tools",
        )
        .join(WORKER_FILENAME),
    );
    candidates.into_iter().find(|p| p.is_file())
}

fn resolve_python() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(env_py) = std::env::var("MOS_DEPTH_PYTHON") {
        if !env_py.trim().is_empty() {
            candidates.push(PathBuf::from(env_py.trim()));
        }
    }
    candidates.push(PathBuf::from(
        "/run/media/koggua/43B58C294509EAD9/ruanjian/Ultimate Vocal Remover/.venv/bin/python",
    ));
    candidates.push(PathBuf::from(
        "/run/media/koggua/43B58C294509EAD9/app edit/GPT-SoVITS-Desktop/.venv/bin/python",
    ));
    candidates.push(PathBuf::from(
        "/run/media/koggua/43B58C294509EAD9/ruanjian/alh-pro/py-env/bin/python",
    ));
    candidates.into_iter().find(|p| p.is_file())
}

pub fn is_available(explicit_model_path: &str, variant: ModelVariant) -> bool {
    let Some(model) = resolve_model_path(explicit_model_path, variant) else {
        return false;
    };
    resolve_worker_script(&model).is_some() && resolve_python().is_some()
}

fn spawn_worker(model_path: &Path) -> Result<Worker, String> {
    let script = resolve_worker_script(model_path)
        .ok_or_else(|| format!("missing {WORKER_FILENAME}"))?;
    let py =
        resolve_python().ok_or_else(|| "no python runtime with onnxruntime found".to_owned())?;
    let mut child = Command::new(py)
        .arg(script)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("failed to spawn depth worker: {e}"))?;
    let stdin = child.stdin.take().ok_or("depth worker stdin unavailable")?;
    let stdout = child
        .stdout
        .take()
        .ok_or("depth worker stdout unavailable")?;
    Ok(Worker {
        child,
        stdin,
        stdout,
    })
}

pub fn frame_hash(pixels: &[f32], w: usize, h: usize) -> u64 {
    let mut hasher = DefaultHasher::new();
    w.hash(&mut hasher);
    h.hash(&mut hasher);
    let n = w.saturating_mul(h);
    let step = (n / 2048).max(1);
    let mut i = 0usize;
    while i < n {
        let o = i * 4;
        if o + 3 < pixels.len() {
            hasher.write_u32(pixels[o].to_bits());
            hasher.write_u32(pixels[o + 1].to_bits());
            hasher.write_u32(pixels[o + 2].to_bits());
            hasher.write_u32(pixels[o + 3].to_bits());
        }
        i += step;
    }
    hasher.finish()
}

fn infer_dims(w: usize, h: usize) -> (usize, usize) {
    let long = w.max(h).max(1);
    let target_long = long.min(MAX_INFER_SIDE).max(140);
    let (rw, rh) = if w >= h {
        let tw = ((target_long as f64) / 14.0).round().max(1.0) as usize * 14;
        let th = ((h as f64 * (tw as f64 / w as f64)) / 14.0).round().max(1.0) as usize * 14;
        (tw, th)
    } else {
        let th = ((target_long as f64) / 14.0).round().max(1.0) as usize * 14;
        let tw = ((w as f64 * (th as f64 / h as f64)) / 14.0).round().max(1.0) as usize * 14;
        (tw, th)
    };
    (rw.max(14).min(2048), rh.max(14).min(2048))
}

fn downsample_rgb_u8(pixels: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    let mut rgb = vec![0u8; dw * dh * 3];
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;
        for x in 0..dw {
            let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;
            let sample = |px: usize, py: usize| -> [f32; 3] {
                let o = (py * sw + px) * 4;
                let a = pixels[o + 3];
                if a.is_finite() && a > 1e-4 {
                    let inv = 1.0 / a.min(1.0);
                    [
                        (pixels[o] * inv).clamp(0.0, 1.0),
                        (pixels[o + 1] * inv).clamp(0.0, 1.0),
                        (pixels[o + 2] * inv).clamp(0.0, 1.0),
                    ]
                } else {
                    [0.0, 0.0, 0.0]
                }
            };
            let c00 = sample(x0, y0);
            let c10 = sample(x1, y0);
            let c01 = sample(x0, y1);
            let c11 = sample(x1, y1);
            let dst = (y * dw + x) * 3;
            for ch in 0..3 {
                let top = c00[ch] + (c10[ch] - c00[ch]) * wx;
                let bot = c01[ch] + (c11[ch] - c01[ch]) * wx;
                let v = top + (bot - top) * wy;
                rgb[dst + ch] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    rgb
}

fn upsample_depth_bilinear(
    src: &[f32],
    sw: usize,
    sh: usize,
    pixels: &[f32],
    dw: usize,
    dh: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; dw * dh];
    let sx_scale = sw as f32 / dw as f32;
    let sy_scale = sh as f32 / dh as f32;
    for y in 0..dh {
        let fy = ((y as f32 + 0.5) * sy_scale - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f32;
        for x in 0..dw {
            let i = y * dw + x;
            let a = pixels[i * 4 + 3];
            if !a.is_finite() || a <= 0.005 {
                out[i] = 0.0;
                continue;
            }
            let fx = ((x as f32 + 0.5) * sx_scale - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f32;
            let d00 = src[y0 * sw + x0];
            let d10 = src[y0 * sw + x1];
            let d01 = src[y1 * sw + x0];
            let d11 = src[y1 * sw + x1];
            let top = d00 + (d10 - d00) * wx;
            let bot = d01 + (d11 - d01) * wx;
            let v = top + (bot - top) * wy;
            out[i] = if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
    }
    out
}

fn call_worker(
    worker: &mut Worker,
    model_path: &Path,
    dw: usize,
    dh: usize,
    rgb: &[u8],
) -> Result<(usize, usize, Vec<f32>), String> {
    let pbytes = model_path.to_string_lossy().into_owned().into_bytes();
    let mut hdr = [0u8; 16];
    hdr[0..4].copy_from_slice(MAGIC);
    hdr[4..8].copy_from_slice(&(dw as u32).to_le_bytes());
    hdr[8..12].copy_from_slice(&(dh as u32).to_le_bytes());
    hdr[12..16].copy_from_slice(&(pbytes.len() as u32).to_le_bytes());
    worker.stdin.write_all(&hdr).map_err(|e| e.to_string())?;
    worker.stdin.write_all(&pbytes).map_err(|e| e.to_string())?;
    worker.stdin.write_all(rgb).map_err(|e| e.to_string())?;
    worker.stdin.flush().map_err(|e| e.to_string())?;

    let mut rhdr = [0u8; 12];
    worker
        .stdout
        .read_exact(&mut rhdr)
        .map_err(|e| e.to_string())?;
    let status = u32::from_le_bytes([rhdr[0], rhdr[1], rhdr[2], rhdr[3]]);
    let a = u32::from_le_bytes([rhdr[4], rhdr[5], rhdr[6], rhdr[7]]) as usize;
    let b = u32::from_le_bytes([rhdr[8], rhdr[9], rhdr[10], rhdr[11]]) as usize;
    if status != 0 {
        let mut msg = vec![0u8; a.min(4096)];
        worker
            .stdout
            .read_exact(&mut msg)
            .map_err(|e| e.to_string())?;
        return Err(String::from_utf8_lossy(&msg).into_owned());
    }
    let count = a.checked_mul(b).ok_or("depth output overflow")?;
    let mut raw = vec![0u8; count * 4];
    worker
        .stdout
        .read_exact(&mut raw)
        .map_err(|e| e.to_string())?;
    let depth: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok((a, b, depth))
}

/// Estimate normalized depth `[0, 1]` (`1.0` = near, `0.0` = far) using Depth Anything V2 ONNX.
pub fn estimate(
    pixels: &[f32],
    width: usize,
    height: usize,
    explicit_model_path: &str,
    variant: ModelVariant,
) -> Result<Vec<f32>, String> {
    let model = resolve_model_path(explicit_model_path, variant)
        .ok_or_else(|| "depth ONNX model not found".to_owned())?;
    let n = width.checked_mul(height).ok_or("image dimensions overflow")?;
    if n == 0 {
        return Ok(Vec::new());
    }
    if pixels.len() < n * 4 {
        return Err("pixel buffer shorter than width * height * 4".to_owned());
    }

    let hash = frame_hash(pixels, width, height);
    if let Ok(mut guard) = cache_slot().lock() {
        if let Some(hit) = guard.get(hash, width, height, &model) {
            return Ok(hit);
        }
    }

    let (dw, dh) = infer_dims(width, height);
    let rgb = downsample_rgb_u8(pixels, width, height, dw, dh);

    let (ow, oh, low_depth) = {
        let mut guard = worker_slot()
            .lock()
            .map_err(|_| "depth worker lock poisoned")?;
        if guard.is_none() {
            *guard = Some(spawn_worker(&model)?);
        }
        let first_try = match guard.as_mut() {
            Some(w) => call_worker(w, &model, dw, dh, &rgb),
            None => Err("worker missing".to_owned()),
        };
        match first_try {
            Ok(res) => res,
            Err(_) => {
                // Retry once with a fresh worker in case the previous process exited.
                *guard = None;
                let mut nw = spawn_worker(&model)?;
                let res = call_worker(&mut nw, &model, dw, dh, &rgb)?;
                *guard = Some(nw);
                res
            }
        }
    };

    let depth = upsample_depth_bilinear(&low_depth, ow, oh, pixels, width, height);
    if let Ok(mut guard) = cache_slot().lock() {
        guard.put(hash, width, height, model, depth.clone());
    }
    Ok(depth)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lru_cache_evicts_least_recently_used() {
        let mut cache = LruCache::new(3);
        let p = PathBuf::from("test.onnx");
        cache.put(1, 2, 2, p.clone(), vec![1.0]);
        cache.put(2, 2, 2, p.clone(), vec![2.0]);
        cache.put(3, 2, 2, p.clone(), vec![3.0]);
        // Touch key 1 so key 2 becomes LRU.
        assert_eq!(cache.get(1, 2, 2, &p), Some(vec![1.0]));
        cache.put(4, 2, 2, p.clone(), vec![4.0]);
        assert_eq!(cache.get(2, 2, 2, &p), None);
        assert_eq!(cache.get(1, 2, 2, &p), Some(vec![1.0]));
        assert_eq!(cache.get(3, 2, 2, &p), Some(vec![3.0]));
        assert_eq!(cache.get(4, 2, 2, &p), Some(vec![4.0]));
    }
}
