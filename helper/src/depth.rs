// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 MOSSLS

//! Pure-Rust depth estimation, LRU-cached multi-cue fallback, edge-aware guided
//! filtering, and spatial smoothing for `mos.depthmap`.

use std::collections::VecDeque;
use std::sync::{Mutex, OnceLock};
use std::thread;

const MIN_PARALLEL_PIXELS: usize = 16_384;
const MAX_THREADS: usize = 16;
const BUILTIN_LRU_CAPACITY: usize = 16;

/// Request passed to any [`DepthEstimator`] implementation.
pub struct DepthEstimateRequest<'a> {
    pub pixels: &'a [f32],
    pub width: usize,
    pub height: usize,
    pub model_path: &'a str,
}

/// Backend trait allowing local ML depth models (Depth Anything V2 Small ONNX)
/// and the built-in multi-cue estimator to share one interface.
pub trait DepthEstimator: Sync {
    #[allow(dead_code)]
    fn name(&self) -> &'static str;
    fn is_available(&self, model_path: &str) -> bool;
    fn estimate(&self, req: &DepthEstimateRequest<'_>) -> Result<Vec<f32>, String>;
}

/// Built-in zero-dependency multi-cue monocular depth estimator with 16-entry LRU cache.
pub struct BuiltinAutoDepthEstimator;

/// Local Depth Anything V2 ONNX backend via resident `mos_depth_worker.py`.
pub struct OnnxDepthEstimator {
    pub variant: crate::onnx_depth::ModelVariant,
}

struct BuiltinCacheEntry {
    hash: u64,
    w: usize,
    h: usize,
    depth: Vec<f32>,
}

struct BuiltinLru {
    cap: usize,
    entries: VecDeque<BuiltinCacheEntry>,
}

impl BuiltinLru {
    fn new(cap: usize) -> Self {
        Self {
            cap: cap.max(1),
            entries: VecDeque::with_capacity(cap.max(1)),
        }
    }

    fn get(&mut self, hash: u64, w: usize, h: usize) -> Option<Vec<f32>> {
        let pos = self
            .entries
            .iter()
            .position(|e| e.hash == hash && e.w == w && e.h == h)?;
        let entry = self.entries.remove(pos)?;
        let cloned = entry.depth.clone();
        self.entries.push_back(entry);
        Some(cloned)
    }

    fn put(&mut self, hash: u64, w: usize, h: usize, depth: Vec<f32>) {
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.hash == hash && e.w == w && e.h == h)
        {
            self.entries.remove(pos);
        }
        while self.entries.len() >= self.cap {
            self.entries.pop_front();
        }
        self.entries.push_back(BuiltinCacheEntry { hash, w, h, depth });
    }
}

fn builtin_cache() -> &'static Mutex<BuiltinLru> {
    static C: OnceLock<Mutex<BuiltinLru>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(BuiltinLru::new(BUILTIN_LRU_CAPACITY)))
}

impl DepthEstimator for OnnxDepthEstimator {
    fn name(&self) -> &'static str {
        match self.variant {
            crate::onnx_depth::ModelVariant::Small => "depth-anything-v2-small-onnx",
            crate::onnx_depth::ModelVariant::Base => "depth-anything-v2-base-onnx",
        }
    }

    fn is_available(&self, model_path: &str) -> bool {
        crate::onnx_depth::is_available(model_path, self.variant)
    }

    fn estimate(&self, req: &DepthEstimateRequest<'_>) -> Result<Vec<f32>, String> {
        crate::onnx_depth::estimate(req.pixels, req.width, req.height, req.model_path, self.variant)
    }
}

impl DepthEstimator for BuiltinAutoDepthEstimator {
    fn name(&self) -> &'static str {
        "builtin-multicue"
    }

    fn is_available(&self, _model_path: &str) -> bool {
        true
    }

    fn estimate(&self, req: &DepthEstimateRequest<'_>) -> Result<Vec<f32>, String> {
        let w = req.width;
        let h = req.height;
        let n = w.checked_mul(h).ok_or("image dimensions overflow")?;
        if n == 0 {
            return Ok(Vec::new());
        }
        if req.pixels.len() < n * 4 {
            return Err("pixel buffer shorter than width * height * 4".to_owned());
        }

        let hash = crate::onnx_depth::frame_hash(req.pixels, w, h);
        if let Ok(mut guard) = builtin_cache().lock() {
            if let Some(hit) = guard.get(hash, w, h) {
                return Ok(hit);
            }
        }

        let depth = estimate_builtin_raw(req.pixels, w, h)?;
        if let Ok(mut guard) = builtin_cache().lock() {
            guard.put(hash, w, h, depth.clone());
        }
        Ok(depth)
    }
}

/// Resolve raw normalized depth `[0, 1]` (`1.0` = near, `0.0` = far).
/// When `variant` is `Some(v)` and the local ONNX runtime + model are available,
/// runs the requested Depth Anything V2 model (falling back cleanly to the built-in
/// multi-cue estimator if unavailable or if inference returns an error).
pub fn estimate_depth(
    pixels: &[f32],
    width: usize,
    height: usize,
    variant: Option<crate::onnx_depth::ModelVariant>,
    model_path: &str,
) -> Result<Vec<f32>, String> {
    let req = DepthEstimateRequest {
        pixels,
        width,
        height,
        model_path,
    };
    if let Some(v) = variant {
        let est = OnnxDepthEstimator { variant: v };
        if est.is_available(model_path) {
            if let Ok(d) = est.estimate(&req) {
                return Ok(d);
            }
        }
    }
    BuiltinAutoDepthEstimator.estimate(&req)
}

fn estimate_builtin_raw(pixels: &[f32], w: usize, h: usize) -> Result<Vec<f32>, String> {
    let n = w * h;
    let mut luma = vec![0.0f32; n];
    let mut alpha = vec![0.0f32; n];
    let mut sat = vec![0.0f32; n];
    let mut warmth = vec![0.0f32; n];

    let mut alpha_sum = 0.0f64;
    let mut cx_sum = 0.0f64;
    let mut cy_sum = 0.0f64;
    let mut transparent_count = 0usize;

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let i = row + x;
            let o = i * 4;
            let a = sanitize(pixels[o + 3]).clamp(0.0, 1.0);
            alpha[i] = a;
            if a < 0.95 {
                transparent_count += 1;
            }
            let (r, g, b) = unpremul_rgb(pixels[o], pixels[o + 1], pixels[o + 2], a);
            let rc = r / (1.0 + r.max(0.0) * 0.25);
            let gc = g / (1.0 + g.max(0.0) * 0.25);
            let bc = b / (1.0 + b.max(0.0) * 0.25);

            let y_val = (0.2126 * rc + 0.7152 * gc + 0.0722 * bc).clamp(0.0, 1.0);
            let max_c = rc.max(gc).max(bc);
            let min_c = rc.min(gc).min(bc);
            let s_val = if max_c > 1e-4 {
                ((max_c - min_c) / max_c).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let w_val = (0.5 + 0.5 * (rc - bc)).clamp(0.0, 1.0);

            luma[i] = y_val;
            sat[i] = s_val;
            warmth[i] = w_val;

            if a > 0.05 {
                let aw = a as f64;
                alpha_sum += aw;
                cx_sum += aw * (x as f64 + 0.5);
                cy_sum += aw * (y as f64 + 0.5);
            }
        }
    }

    let (centroid_x, centroid_y) = if alpha_sum > 1.0 {
        (
            (cx_sum / alpha_sum) as f32 / (w as f32).max(1.0),
            (cy_sum / alpha_sum) as f32 / (h as f32).max(1.0),
        )
    } else {
        (0.5, 0.5)
    };

    let ref_dim = (w.max(h) as f32).max(1.0);
    let detail_r = (ref_dim * 0.012).round().clamp(2.0, 18.0) as usize;
    let guide_r = (ref_dim * 0.022).round().clamp(3.0, 28.0) as usize;
    let coarse_r = (ref_dim * 0.06).round().clamp(6.0, 64.0) as usize;

    let luma_fine = box_blur_2d(&luma, w, h, detail_r);
    let luma_coarse = box_blur_2d(&luma, w, h, coarse_r);

    let mut detail = vec![0.0f32; n];
    for i in 0..n {
        let hf = (luma[i] - luma_fine[i]).abs();
        let grad = local_grad_mag(&luma, w, h, i);
        detail[i] = (hf * 3.0 + grad * 1.4).clamp(0.0, 1.0);
    }
    let detail_smooth = box_blur_2d(&detail, w, h, detail_r * 2);

    let alpha_frac = transparent_count as f32 / n as f32;
    let bevel_weight = ((alpha_frac - 0.015) / 0.12).clamp(0.0, 1.0) * 0.52;
    let bevel = if bevel_weight > 0.001 {
        alpha_bevel_dome(&alpha, w, h)
    } else {
        Vec::new()
    };

    let mut raw = vec![0.0f32; n];
    let wf = w.max(1) as f32;
    let hf = h.max(1) as f32;
    let inv_h = if h > 1 { 1.0 / (h - 1) as f32 } else { 0.0 };
    let inv_base = 1.0 - bevel_weight;

    for y in 0..h {
        let v_prior = y as f32 * inv_h;
        let dy = (y as f32 + 0.5) / hf - centroid_y;
        let row = y * w;
        for x in 0..w {
            let i = row + x;
            let a = alpha[i];
            if a <= 1e-4 {
                raw[i] = 0.0;
                continue;
            }
            let dx = (x as f32 + 0.5) / wf - centroid_x;
            let r2 = (dx * dx + dy * dy) / 0.42;
            let radial = (-r2).exp();

            let tonal = 0.65 * luma_coarse[i] + 0.35 * luma[i];
            let cue = 0.34 * tonal
                + 0.18 * detail_smooth[i]
                + 0.12 * sat[i]
                + 0.08 * warmth[i]
                + 0.16 * v_prior
                + 0.12 * radial;

            let combined = if !bevel.is_empty() {
                inv_base * cue + bevel_weight * bevel[i]
            } else {
                cue
            };
            raw[i] = combined.clamp(0.0, 1.0);
        }
    }

    let mut depth = guided_filter(&luma, &raw, w, h, guide_r, 0.015);
    normalize_percentile(&mut depth, &alpha);

    for i in 0..n {
        if alpha[i] <= 1e-4 {
            depth[i] = 0.0;
        } else {
            depth[i] = depth[i].clamp(0.0, 1.0);
        }
    }

    Ok(depth)
}

#[inline]
pub fn sanitize(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

#[inline]
pub fn unpremul_rgb(r: f32, g: f32, b: f32, a: f32) -> (f32, f32, f32) {
    let a_c = sanitize(a);
    if a_c <= 1e-5 {
        return (0.0, 0.0, 0.0);
    }
    let inv = a_c.recip();
    (
        sanitize(r * inv).max(0.0),
        sanitize(g * inv).max(0.0),
        sanitize(b * inv).max(0.0),
    )
}

/// Smooth a scalar depth map using a separable Gaussian / 3-pass box approximation.
pub fn smooth_depth(src: &[f32], w: usize, h: usize, radius_px: f32) -> Vec<f32> {
    if radius_px <= 0.1 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let r = radius_px.clamp(0.1, 64.0);
    if r < 1.5 {
        return gaussian_small_2d(src, w, h, r);
    }
    let box_r = ((r * 0.65).round() as usize).max(1);
    let p1 = box_blur_2d(src, w, h, box_r);
    let p2 = box_blur_2d(&p1, w, h, box_r);
    box_blur_2d(&p2, w, h, box_r)
}

/// Linear-time O(N) edge-aware guided filter (He et al. 2010).
pub fn guided_filter(
    guide: &[f32],
    src: &[f32],
    w: usize,
    h: usize,
    radius: usize,
    eps: f32,
) -> Vec<f32> {
    let n = w * h;
    if radius == 0 || n == 0 {
        return src.to_vec();
    }
    let mut ii = vec![0.0f32; n];
    let mut ip = vec![0.0f32; n];
    for i in 0..n {
        ii[i] = guide[i] * guide[i];
        ip[i] = guide[i] * src[i];
    }

    let mean_i = box_blur_2d(guide, w, h, radius);
    let mean_p = box_blur_2d(src, w, h, radius);
    let mean_ii = box_blur_2d(&ii, w, h, radius);
    let mean_ip = box_blur_2d(&ip, w, h, radius);

    let mut a = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    for i in 0..n {
        let var_i = (mean_ii[i] - mean_i[i] * mean_i[i]).max(0.0);
        let cov_ip = mean_ip[i] - mean_i[i] * mean_p[i];
        let ai = cov_ip / (var_i + eps);
        a[i] = sanitize(ai);
        b[i] = sanitize(mean_p[i] - ai * mean_i[i]);
    }

    let mean_a = box_blur_2d(&a, w, h, radius);
    let mean_b = box_blur_2d(&b, w, h, radius);

    let mut out = vec![0.0f32; n];
    for i in 0..n {
        out[i] = sanitize(mean_a[i] * guide[i] + mean_b[i]).clamp(0.0, 1.0);
    }
    out
}

#[inline]
fn local_grad_mag(luma: &[f32], w: usize, h: usize, i: usize) -> f32 {
    let x = i % w;
    let y = i / w;
    let xl = x.saturating_sub(1);
    let xr = (x + 1).min(w - 1);
    let yu = y.saturating_sub(1);
    let yd = (y + 1).min(h - 1);
    let gx = luma[y * w + xr] - luma[y * w + xl];
    let gy = luma[yd * w + x] - luma[yu * w + x];
    (gx * gx + gy * gy).sqrt()
}

/// Two-pass chamfer distance transform normalized into a smooth bevel dome `[0, 1]`.
fn alpha_bevel_dome(alpha: &[f32], w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    let inf = (w + h) as f32 + 10.0;
    let mut dist = vec![inf; n];
    for i in 0..n {
        if alpha[i] <= 0.05 {
            dist[i] = 0.0;
        }
    }
    let diag = std::f32::consts::SQRT_2;
    let knight = 5.0_f32.sqrt();

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let i = row + x;
            let mut d = dist[i];
            if d == 0.0 {
                continue;
            }
            if x > 0 {
                d = d.min(dist[i - 1] + 1.0);
            }
            if y > 0 {
                let up = i - w;
                d = d.min(dist[up] + 1.0);
                if x > 0 {
                    d = d.min(dist[up - 1] + diag);
                }
                if x + 1 < w {
                    d = d.min(dist[up + 1] + diag);
                }
                if x > 1 {
                    d = d.min(dist[up - 2] + knight);
                }
                if x + 2 < w {
                    d = d.min(dist[up + 2] + knight);
                }
            }
            if y > 1 {
                let up2 = i - 2 * w;
                if x > 0 {
                    d = d.min(dist[up2 - 1] + knight);
                }
                if x + 1 < w {
                    d = d.min(dist[up2 + 1] + knight);
                }
            }
            dist[i] = d;
        }
    }

    let mut max_d = 0.0f32;
    for y in (0..h).rev() {
        let row = y * w;
        for x in (0..w).rev() {
            let i = row + x;
            let mut d = dist[i];
            if d > 0.0 {
                if x + 1 < w {
                    d = d.min(dist[i + 1] + 1.0);
                }
                if y + 1 < h {
                    let dn = i + w;
                    d = d.min(dist[dn] + 1.0);
                    if x + 1 < w {
                        d = d.min(dist[dn + 1] + diag);
                    }
                    if x > 0 {
                        d = d.min(dist[dn - 1] + diag);
                    }
                    if x + 2 < w {
                        d = d.min(dist[dn + 2] + knight);
                    }
                    if x > 1 {
                        d = d.min(dist[dn - 2] + knight);
                    }
                }
                if y + 2 < h {
                    let dn2 = i + 2 * w;
                    if x + 1 < w {
                        d = d.min(dist[dn2 + 1] + knight);
                    }
                    if x > 0 {
                        d = d.min(dist[dn2 - 1] + knight);
                    }
                }
                if d < inf && d > max_d {
                    max_d = d;
                }
            }
            dist[i] = d;
        }
    }

    if max_d <= 1e-4 {
        return vec![0.0; n];
    }
    let inv = max_d.recip();
    for d in dist.iter_mut() {
        if *d >= inf || *d <= 0.0 {
            *d = 0.0;
        } else {
            let t = (*d * inv).clamp(0.0, 1.0);
            let om = 1.0 - t;
            *d = (1.0 - om * om).max(0.0).sqrt();
        }
    }
    let blur_r = (w.max(h) as f32 * 0.014).round().clamp(1.0, 10.0) as usize;
    let smoothed = box_blur_2d(&dist, w, h, blur_r);
    box_blur_2d(&smoothed, w, h, blur_r)
}

/// Normalize opaque pixels softly to `[0, 1]` using the 1st and 99th histogram percentiles.
fn normalize_percentile(depth: &mut [f32], alpha: &[f32]) {
    const BINS: usize = 256;
    let mut hist = [0usize; BINS];
    let mut total = 0usize;
    for (i, &d) in depth.iter().enumerate() {
        if alpha[i] <= 1e-4 {
            continue;
        }
        let bin = (d.clamp(0.0, 1.0) * (BINS - 1) as f32).round() as usize;
        hist[bin.min(BINS - 1)] += 1;
        total += 1;
    }
    if total < 16 {
        return;
    }
    let lo_target = total / 100;
    let hi_target = total - total / 100;
    let mut acc = 0usize;
    let mut lo_bin = 0usize;
    let mut hi_bin = BINS - 1;
    let mut found_lo = false;
    for (b, &c) in hist.iter().enumerate() {
        acc += c;
        if !found_lo && acc >= lo_target {
            lo_bin = b;
            found_lo = true;
        }
        if acc >= hi_target {
            hi_bin = b;
            break;
        }
    }
    let lo = lo_bin as f32 / (BINS - 1) as f32;
    let hi = hi_bin as f32 / (BINS - 1) as f32;
    let span = hi - lo;
    if span < 0.03 {
        return;
    }
    let inv = span.recip();
    for (i, d) in depth.iter_mut().enumerate() {
        if alpha[i] <= 1e-4 {
            *d = 0.0;
        } else {
            *d = ((*d - lo) * inv).clamp(0.0, 1.0);
        }
    }
}

/// Separable O(N) clamped box blur using `f64` running sums.
pub fn box_blur_2d(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let n = w * h;
    let mut tmp = vec![0.0f32; n];
    let mut dst = vec![0.0f32; n];
    let inv = 1.0 / (2 * radius + 1) as f64;
    let r = radius as isize;
    let wm1 = (w - 1) as isize;
    let hm1 = (h - 1) as isize;

    let blur_row = |y: usize, row_out: &mut [f32]| {
        let base = y * w;
        let mut acc = src[base] as f64 * (radius + 1) as f64;
        for k in 1..=radius {
            let idx = k.min(w - 1);
            acc += src[base + idx] as f64;
        }
        for x in 0..w {
            row_out[x] = (acc * inv) as f32;
            let xi = x as isize;
            let out_x = (xi - r).clamp(0, wm1) as usize;
            let in_x = (xi + r + 1).clamp(0, wm1) as usize;
            acc += src[base + in_x] as f64 - src[base + out_x] as f64;
        }
    };

    if n >= MIN_PARALLEL_PIXELS && h >= 32 {
        let threads = worker_count(h);
        let chunk_rows = (h + threads - 1) / threads;
        thread::scope(|scope| {
            for (ci, slice) in tmp.chunks_mut(chunk_rows * w).enumerate() {
                let y0 = ci * chunk_rows;
                let rows = slice.len() / w;
                scope.spawn(move || {
                    for rr in 0..rows {
                        blur_row(y0 + rr, &mut slice[rr * w..(rr + 1) * w]);
                    }
                });
            }
        });
    } else {
        for y in 0..h {
            blur_row(y, &mut tmp[y * w..(y + 1) * w]);
        }
    }

    let blur_band = |y0: usize, y1: usize, out_slice: &mut [f32]| {
        let mut acc = vec![0.0f64; w];
        for x in 0..w {
            let mut sum = 0.0f64;
            for ky in (y0 as isize - r)..=(y0 as isize + r) {
                let yy = ky.clamp(0, hm1) as usize;
                sum += tmp[yy * w + x] as f64;
            }
            acc[x] = sum;
        }
        for y in y0..y1 {
            let out_row = (y - y0) * w;
            let yi = y as isize;
            let out_y = (yi - r).clamp(0, hm1) as usize * w;
            let in_y = (yi + r + 1).clamp(0, hm1) as usize * w;
            for x in 0..w {
                out_slice[out_row + x] = (acc[x] * inv) as f32;
                acc[x] += tmp[in_y + x] as f64 - tmp[out_y + x] as f64;
            }
        }
    };

    if n >= MIN_PARALLEL_PIXELS && h >= 32 {
        let threads = worker_count(h);
        let chunk_rows = (h + threads - 1) / threads;
        thread::scope(|scope| {
            for (ci, slice) in dst.chunks_mut(chunk_rows * w).enumerate() {
                let y0 = ci * chunk_rows;
                let y1 = y0 + slice.len() / w;
                scope.spawn(move || blur_band(y0, y1, slice));
            }
        });
    } else {
        blur_band(0, h, &mut dst);
    }

    dst
}

fn gaussian_small_2d(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let radius = (sigma * 3.0).ceil().clamp(1.0, 5.0) as usize;
    let mut kernel = vec![0.0f32; radius * 2 + 1];
    let inv2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut sum = 0.0f32;
    for (i, k) in kernel.iter_mut().enumerate() {
        let d = i as f32 - radius as f32;
        let v = (-d * d * inv2s2).exp();
        *k = v;
        sum += v;
    }
    let inv_sum = sum.recip();
    for k in kernel.iter_mut() {
        *k *= inv_sum;
    }

    let n = w * h;
    let mut tmp = vec![0.0f32; n];
    let mut dst = vec![0.0f32; n];
    let ri = radius as isize;
    let wm1 = (w - 1) as isize;
    let hm1 = (h - 1) as isize;

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, &kv) in kernel.iter().enumerate() {
                let sx = (x as isize + ki as isize - ri).clamp(0, wm1) as usize;
                acc += src[row + sx] * kv;
            }
            tmp[row + x] = acc;
        }
    }
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ki, &kv) in kernel.iter().enumerate() {
                let sy = (y as isize + ki as isize - ri).clamp(0, hm1) as usize;
                acc += tmp[sy * w + x] * kv;
            }
            dst[y * w + x] = acc;
        }
    }
    dst
}

pub(crate) fn worker_count(rows: usize) -> usize {
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .clamp(1, MAX_THREADS)
        .min((rows / 8).max(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_blur_constant_is_exact() {
        let w = 24;
        let h = 18;
        let src = vec![0.42f32; w * h];
        let blurred = box_blur_2d(&src, w, h, 5);
        for &v in &blurred {
            assert!((v - 0.42).abs() < 1e-5, "got {v}");
        }
    }

    #[test]
    fn builtin_depth_is_bounded_and_cached() {
        let w = 48;
        let h = 36;
        let mut px = vec![0.0f32; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let o = (y * w + x) * 4;
                let t = y as f32 / (h - 1) as f32;
                px[o] = t * 0.8 + 0.1;
                px[o + 1] = 0.4;
                px[o + 2] = 0.9 - t * 0.5;
                px[o + 3] = 1.0;
            }
        }
        let d1 = estimate_depth(&px, w, h, None, "").unwrap();
        let d2 = estimate_depth(&px, w, h, None, "").unwrap();
        assert_eq!(d1.len(), w * h);
        assert_eq!(d1, d2);
        let (mut mn, mut mx) = (f32::MAX, f32::MIN);
        for &v in &d1 {
            assert!(v.is_finite() && (0.0..=1.0).contains(&v));
            mn = mn.min(v);
            mx = mx.max(v);
        }
        assert!(mx - mn > 0.2, "depth should vary across gradient: {mn}..{mx}");
    }
}
