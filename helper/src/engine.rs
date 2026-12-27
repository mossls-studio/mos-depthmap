// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 MOSSLS

//! Pure-Rust depth map engine with built-in two-stage temporal deflickering (`mos.depthmap`).
//!
//! Strictly decoupled from protocol, JSON, I/O, and localization so the core algorithm can be
//! reused directly inside EffectCraft plugins/extensions.

use crate::depth::{self, guided_filter, sanitize, smooth_depth, unpremul_rgb, worker_count};

const MIN_ALPHA: f32 = 1e-6;
const STAT_MIN_ALPHA: f32 = 0.05;
const TRIM_FRACTION: f64 = 0.15;
const SCENE_CUT_MAD: f64 = 0.32;
const DIFF_GAIN: f32 = 8.0;
const PARALLEL_MIN_PIXELS: usize = 4096;
const PARALLEL_MIN_ROWS: usize = 16;
const SAMPLE_TARGET: usize = 32_768;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepthBackend {
    AiSmall = 0,
    AiBase = 1,
    BuiltinFast = 2,
}

impl DepthBackend {
    pub fn from_index(idx: i32) -> Self {
        match idx {
            1 => Self::AiBase,
            2 => Self::BuiltinFast,
            _ => Self::AiSmall,
        }
    }

    pub fn model_variant(self) -> Option<crate::onnx_depth::ModelVariant> {
        match self {
            Self::AiSmall => Some(crate::onnx_depth::ModelVariant::Small),
            Self::AiBase => Some(crate::onnx_depth::ModelVariant::Base),
            Self::BuiltinFast => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeflickerMode {
    GlobalOnly = 0,
    GlobalAndMotionAdaptive = 1,
}

impl DeflickerMode {
    pub fn from_index(idx: i32) -> Self {
        match idx {
            0 => Self::GlobalOnly,
            _ => Self::GlobalAndMotionAdaptive,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputMode {
    Grayscale = 0,
    FalseColorTurbo = 1,
    DeflickerDiff = 2,
}

impl OutputMode {
    pub fn from_index(idx: i32) -> Self {
        match idx {
            1 => Self::FalseColorTurbo,
            2 => Self::DeflickerDiff,
            _ => Self::Grayscale,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Params {
    pub backend: DepthBackend,
    pub model_path: String,
    pub deflicker_enable: bool,
    pub deflicker_mode: DeflickerMode,
    pub temporal_window: u32,
    /// Normalized 0.0..=1.0
    pub deflicker_strength: f32,
    /// Normalized 0.01..=1.0
    pub motion_threshold: f32,
    /// Normalized 0.0..=1.0
    pub edge_refine: f32,
    /// Spatial Gaussian smoothing radius in pixels (>= 0.0)
    pub depth_smooth: f32,
    /// Black/far clip in 0.0..=1.0
    pub far_clip: f32,
    /// White/near clip in 0.0..=1.0
    pub near_clip: f32,
    /// Gamma curve exponent in 0.1..=5.0
    pub gamma: f32,
    pub invert: bool,
    pub output_mode: OutputMode,
    pub preserve_alpha: bool,
    /// Normalized 0.0..=1.0
    pub mix: f32,
}

impl Default for Params {
    fn default() -> Self {
        Self {
            backend: DepthBackend::AiSmall,
            model_path: String::new(),
            deflicker_enable: true,
            deflicker_mode: DeflickerMode::GlobalAndMotionAdaptive,
            temporal_window: 2,
            deflicker_strength: 0.80,
            motion_threshold: 0.20,
            edge_refine: 0.35,
            depth_smooth: 0.0,
            far_clip: 0.0,
            near_clip: 1.0,
            gamma: 1.0,
            invert: false,
            output_mode: OutputMode::Grayscale,
            preserve_alpha: true,
            mix: 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FrameMeta {
    pub width: usize,
    pub height: usize,
    pub origin: [f64; 2],
    pub scale: f64,
}

#[derive(Clone, Debug)]
pub struct NeighborFrame {
    pub offset_frames: f64,
    pub meta: FrameMeta,
    pub pixels: Vec<f32>,
}

enum AlignedBuf<'a> {
    Borrowed(&'a [f32]),
    Owned(Vec<f32>),
}

impl<'a> AlignedBuf<'a> {
    fn as_slice(&self) -> &[f32] {
        match self {
            AlignedBuf::Borrowed(s) => s,
            AlignedBuf::Owned(v) => v.as_slice(),
        }
    }
}

/// Depth map rendering never expands outside layer bounds.
pub fn padding(_params: &Params, _scale: f64) -> u32 {
    0
}

/// Returns whether rendering needs neighbor frames via `input_at`.
pub fn needs_neighbors(params: &Params) -> bool {
    params.mix > 0.0
        && params.deflicker_enable
        && (params.deflicker_strength > 0.0 || params.output_mode == OutputMode::DeflickerDiff)
}

/// Normalizes an incoming frame rate safely.
pub fn safe_fps(frame_rate: f64) -> f64 {
    if frame_rate.is_finite() && frame_rate > 0.1 {
        frame_rate
    } else {
        30.0
    }
}

/// Computes deterministic, clamped, deduplicated neighbor timestamps `(time_sec, offset_frames)`.
pub fn neighbor_times(
    time: f64,
    frame_rate: f64,
    frame_range: Option<(f64, f64)>,
    window_frames: u32,
) -> Vec<(f64, f64)> {
    if !time.is_finite() {
        return Vec::new();
    }
    let fps = safe_fps(frame_rate);
    let win = window_frames.clamp(1, 4) as i32;
    let eps = (1e-4 / fps).max(1e-7);

    let bounds = frame_range.and_then(|(a, b)| {
        if a.is_finite() && b.is_finite() {
            Some(if a <= b { (a, b) } else { (b, a) })
        } else {
            None
        }
    });

    let mut out: Vec<(f64, f64)> = Vec::with_capacity((win * 2) as usize);
    for k in -win..=win {
        if k == 0 {
            continue;
        }
        let mut t = time + (k as f64) / fps;
        if let Some((lo, hi)) = bounds {
            t = t.clamp(lo, hi);
        }
        if (t - time).abs() <= eps {
            continue;
        }
        if out.iter().any(|&(prev_t, _)| (t - prev_t).abs() <= eps) {
            continue;
        }
        out.push((t, (t - time) * fps));
    }
    out
}

#[inline]
fn safe_scale(scale: f64) -> f64 {
    if scale.is_finite() && scale > 1e-9 {
        scale
    } else {
        1.0
    }
}

#[inline]
fn luma709(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r.max(0.0) + 0.7152 * g.max(0.0) + 0.0722 * b.max(0.0)
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    if denom <= 1e-9 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn temporal_weight(offset_frames: f64, window_frames: u32) -> f64 {
    let sigma = (window_frames.max(1) as f64).max(1.0);
    let d = if offset_frames.is_finite() {
        offset_frames
    } else {
        sigma
    };
    (-0.5 * (d / sigma) * (d / sigma)).exp().max(1e-4)
}

fn extents_match(a: &FrameMeta, b: &FrameMeta) -> bool {
    a.width == b.width
        && a.height == b.height
        && (a.origin[0] - b.origin[0]).abs() <= 1e-6
        && (a.origin[1] - b.origin[1]).abs() <= 1e-6
        && (safe_scale(a.scale) - safe_scale(b.scale)).abs() <= 1e-6
}

fn sample_rgba_bilinear(src: &[f32], w: usize, h: usize, sx: f64, sy: f64) -> [f32; 4] {
    if w == 0 || h == 0 || sx < -0.5 || sy < -0.5 || sx > w as f64 - 0.5 || sy > h as f64 - 0.5 {
        return [0.0; 4];
    }
    let cx = sx.clamp(0.0, (w - 1) as f64);
    let cy = sy.clamp(0.0, (h - 1) as f64);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = (cx - x0 as f64) as f32;
    let ty = (cy - y0 as f64) as f32;
    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;
    let i00 = (y0 * w + x0) * 4;
    let i10 = (y0 * w + x1) * 4;
    let i01 = (y1 * w + x0) * 4;
    let i11 = (y1 * w + x1) * 4;
    let mut out = [0.0f32; 4];
    for c in 0..4 {
        out[c] = w00 * sanitize(src[i00 + c])
            + w10 * sanitize(src[i10 + c])
            + w01 * sanitize(src[i01 + c])
            + w11 * sanitize(src[i11 + c]);
    }
    out
}

fn sample_scalar_bilinear(src: &[f32], w: usize, h: usize, sx: f64, sy: f64) -> f32 {
    if w == 0 || h == 0 || sx < -0.5 || sy < -0.5 || sx > w as f64 - 0.5 || sy > h as f64 - 0.5 {
        return 0.0;
    }
    let cx = sx.clamp(0.0, (w - 1) as f64);
    let cy = sy.clamp(0.0, (h - 1) as f64);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = (cx - x0 as f64) as f32;
    let ty = (cy - y0 as f64) as f32;
    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;
    sanitize(
        w00 * src[y0 * w + x0]
            + w10 * src[y0 * w + x1]
            + w01 * src[y1 * w + x0]
            + w11 * src[y1 * w + x1],
    )
    .clamp(0.0, 1.0)
}

fn align_neighbor_rgba<'a>(cur: &FrameMeta, nb: &'a NeighborFrame) -> AlignedBuf<'a> {
    if extents_match(cur, &nb.meta) {
        return AlignedBuf::Borrowed(&nb.pixels);
    }
    let mut out = vec![0.0f32; cur.width * cur.height * 4];
    let cur_scale = safe_scale(cur.scale);
    let nb_scale = safe_scale(nb.meta.scale);
    let ratio = nb_scale / cur_scale;
    for y in 0..cur.height {
        let ly = (y as f64 + 0.5) / cur_scale + cur.origin[1] / cur_scale;
        let sy = (ly - nb.meta.origin[1] / nb_scale) * nb_scale - 0.5;
        let row = y * cur.width * 4;
        for x in 0..cur.width {
            let sx = ((x as f64 + 0.5) * ratio)
                + (cur.origin[0] - nb.meta.origin[0]) * ratio
                - 0.5;
            let s = sample_rgba_bilinear(&nb.pixels, nb.meta.width, nb.meta.height, sx, sy);
            let dst = row + x * 4;
            out[dst..dst + 4].copy_from_slice(&s);
        }
    }
    AlignedBuf::Owned(out)
}

fn align_depth_map(cur: &FrameMeta, nb_meta: &FrameMeta, nb_depth: Vec<f32>) -> Vec<f32> {
    if extents_match(cur, nb_meta) {
        return nb_depth;
    }
    let mut out = vec![0.0f32; cur.width * cur.height];
    let cur_scale = safe_scale(cur.scale);
    let nb_scale = safe_scale(nb_meta.scale);
    let ratio = nb_scale / cur_scale;
    for y in 0..cur.height {
        let ly = (y as f64 + 0.5) / cur_scale + cur.origin[1] / cur_scale;
        let sy = (ly - nb_meta.origin[1] / nb_scale) * nb_scale - 0.5;
        let row = y * cur.width;
        for x in 0..cur.width {
            let sx = ((x as f64 + 0.5) * ratio)
                + (cur.origin[0] - nb_meta.origin[0]) * ratio
                - 0.5;
            out[row + x] =
                sample_scalar_bilinear(&nb_depth, nb_meta.width, nb_meta.height, sx, sy);
        }
    }
    out
}

/// Sampled global RGB MAD between two aligned RGBA frames (used as scene-cut guard).
fn frame_rgb_mad(cur: &[f32], nb: &[f32], w: usize, h: usize) -> f64 {
    let n = w * h;
    if n == 0 {
        return 0.0;
    }
    let step = (n / SAMPLE_TARGET).max(1);
    let mut sum = 0.0f64;
    let mut count = 0u64;
    let mut i = 0usize;
    while i < n {
        let o = i * 4;
        let ca = sanitize(cur[o + 3]).clamp(0.0, 1.0);
        let na = sanitize(nb[o + 3]).clamp(0.0, 1.0);
        if ca > STAT_MIN_ALPHA && na > STAT_MIN_ALPHA {
            let (cr, cg, cb) = unpremul_rgb(cur[o], cur[o + 1], cur[o + 2], ca);
            let (nr, ng, nb_c) = unpremul_rgb(nb[o], nb[o + 1], nb[o + 2], na);
            let diff = ((cr - nr).abs() + (cg - ng).abs() + (cb - nb_c).abs()) * (1.0 / 3.0);
            sum += diff.clamp(0.0, 1.0) as f64;
            count += 1;
        }
        i += step;
    }
    if count == 0 {
        0.0
    } else {
        sum / count as f64
    }
}

/// Compute 15% trimmed `(mean, std)` of a depth map over opaque pixels (`a > 0.05`).
fn robust_depth_stats(depth: &[f32], rgba: &[f32], w: usize, h: usize) -> Option<(f64, f64)> {
    let n = w * h;
    if n == 0 {
        return None;
    }
    let step = (n / SAMPLE_TARGET).max(1);
    let mut samples = Vec::with_capacity(n / step + 1);
    let mut i = 0usize;
    while i < n {
        let a = sanitize(rgba[i * 4 + 3]).clamp(0.0, 1.0);
        if a > STAT_MIN_ALPHA {
            samples.push(sanitize(depth[i]).clamp(0.0, 1.0) as f64);
        }
        i += step;
    }
    if samples.len() < 4 {
        return None;
    }
    samples.sort_by(|a, b| a.total_cmp(b));
    let trim = ((samples.len() as f64) * TRIM_FRACTION).floor() as usize;
    let slice = if trim * 2 < samples.len() {
        &samples[trim..samples.len() - trim]
    } else {
        &samples[..]
    };
    let len = slice.len() as f64;
    let mean = slice.iter().copied().sum::<f64>() / len;
    let var = slice
        .iter()
        .map(|&v| {
            let d = v - mean;
            d * d
        })
        .sum::<f64>()
        / len;
    Some((mean, var.sqrt()))
}

/// Affine-stabilize a single depth map toward `(target_mean, target_std)`.
fn apply_affine_stab(
    depth: &[f32],
    src_stats: (f64, f64),
    target_stats: (f64, f64),
    blend: f32,
) -> Vec<f32> {
    let (sm, ss) = src_stats;
    let (tm, ts) = target_stats;
    let scale = if ss > 1e-4 && ts > 1e-4 {
        (ts / ss).clamp(0.5, 2.0)
    } else {
        1.0
    };
    let b = blend.clamp(0.0, 1.0);
    let inv = 1.0 - b;
    depth
        .iter()
        .map(|&d| {
            let df = sanitize(d).clamp(0.0, 1.0);
            let mapped = (((df as f64 - sm) * scale) + tm).clamp(0.0, 1.0) as f32;
            (df * inv + mapped * b).clamp(0.0, 1.0)
        })
        .collect()
}

/// Polynomial approximation of Google's Turbo colormap (`t in [0, 1] -> [r, g, b]`).
pub fn turbo_colormap(t: f32) -> [f32; 3] {
    let x = t.clamp(0.0, 1.0);
    let x2 = x * x;
    let x3 = x2 * x;
    let x4 = x3 * x;
    let x5 = x4 * x;
    let r = 0.13572138 + 4.61539260 * x - 42.66032258 * x2 + 132.13108234 * x3
        - 152.94239396 * x4
        + 59.28637943 * x5;
    let g = 0.09140261 + 2.19418839 * x + 4.84296658 * x2 - 14.18503333 * x3
        + 4.27729857 * x4
        + 2.82956604 * x5;
    let b = 0.10667330 + 12.64194608 * x - 60.58204836 * x2 + 110.36276771 * x3
        - 89.90310912 * x4
        + 27.34824973 * x5;
    [r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]
}

struct PreparedNeighbor<'a> {
    temporal_weight: f32,
    pixels: AlignedBuf<'a>,
    depth: Vec<f32>,
    stats: Option<(f64, f64)>,
}

/// Render a standalone depth map with optional two-stage temporal deflickering.
pub fn render(
    pixels: &mut [f32],
    cur_meta: FrameMeta,
    neighbors: &[NeighborFrame],
    params: &Params,
) -> Result<(), String> {
    let w = cur_meta.width;
    let h = cur_meta.height;
    let n = w.checked_mul(h).ok_or("image dimensions overflow")?;
    let n_floats = n.checked_mul(4).ok_or("pixel buffer overflow")?;
    if n == 0 {
        return Ok(());
    }
    if pixels.len() < n_floats {
        return Err("pixel buffer shorter than width * height * 4".to_owned());
    }

    let mix = params.mix.clamp(0.0, 1.0);
    if mix <= 0.0 {
        return Ok(());
    }

    let variant = params.backend.model_variant();
    let src_copy = pixels[..n_floats].to_vec();

    // Estimate raw depth for the current frame.
    let cur_d = depth::estimate_depth(&src_copy, w, h, variant, &params.model_path)?;
    let raw_d = if params.output_mode == OutputMode::DeflickerDiff {
        Some(cur_d.clone())
    } else {
        None
    };

    // Two-stage temporal deflicker.
    let strength = params.deflicker_strength.clamp(0.0, 1.0);
    let align_strength = if params.output_mode == OutputMode::DeflickerDiff {
        1.0
    } else {
        strength
    };

    let mut depth_map = if needs_neighbors(params) && !neighbors.is_empty() {
        let mut prepared: Vec<PreparedNeighbor<'_>> = Vec::with_capacity(neighbors.len());
        for nb in neighbors {
            if nb.meta.width == 0 || nb.meta.height == 0 || nb.pixels.len() < nb.meta.width * nb.meta.height * 4 {
                continue;
            }
            // Align RGBA first and run the scene-cut guard before spending depth compute if we haven't cached it.
            let aligned_px = align_neighbor_rgba(&cur_meta, nb);
            if frame_rgb_mad(&src_copy, aligned_px.as_slice(), w, h) > SCENE_CUT_MAD {
                continue;
            }
            // Estimate depth at the neighbor's native frame dimensions FIRST for maximum LRU cache hits!
            let nb_raw = depth::estimate_depth(
                &nb.pixels,
                nb.meta.width,
                nb.meta.height,
                variant,
                &params.model_path,
            )?;
            let nb_d = align_depth_map(&cur_meta, &nb.meta, nb_raw);
            let stats = robust_depth_stats(&nb_d, aligned_px.as_slice(), w, h);
            let tw = temporal_weight(nb.offset_frames, params.temporal_window) as f32;
            prepared.push(PreparedNeighbor {
                temporal_weight: tw,
                pixels: aligned_px,
                depth: nb_d,
                stats,
            });
        }

        if prepared.is_empty() {
            cur_d
        } else {
            // Stage A: Global affine stabilization (mean & std alignment).
            let cur_stats = robust_depth_stats(&cur_d, &src_copy, w, h);
            let (cur_global, target_stats) = if let Some((cm, cs)) = cur_stats {
                let mut w_sum = 1.0f64;
                let mut m_sum = cm;
                let mut s_sum = cs;
                for nb in &prepared {
                    if let Some((nm, ns)) = nb.stats {
                        let tw = nb.temporal_weight as f64;
                        w_sum += tw;
                        m_sum += tw * nm;
                        s_sum += tw * ns;
                    }
                }
                let tgt = (m_sum / w_sum, s_sum / w_sum);
                (apply_affine_stab(&cur_d, (cm, cs), tgt, align_strength), Some(tgt))
            } else {
                (cur_d, None)
            };

            if params.deflicker_mode == DeflickerMode::GlobalOnly || align_strength <= 0.0 {
                cur_global
            } else {
                // Align neighbor depth maps to the same global target stats before bilateral fusion.
                let nb_aligned_d: Vec<Vec<f32>> = prepared
                    .iter()
                    .map(|nb| match (nb.stats, target_stats) {
                        (Some(ns), Some(tgt)) => apply_affine_stab(&nb.depth, ns, tgt, 1.0),
                        _ => nb.depth.clone(),
                    })
                    .collect();

                // Stage B: Motion-adaptive temporal bilateral fusion.
                let threshold = params.motion_threshold.clamp(0.01, 1.0);
                let soft_lo = 0.55 * threshold;
                let depth_sigma = 0.08 + 0.25 * threshold;
                let inv_2sig2 = 0.5 / (depth_sigma * depth_sigma);
                let inv_str = 1.0 - align_strength;

                let nb_px_refs: Vec<&[f32]> = prepared.iter().map(|p| p.pixels.as_slice()).collect();
                let nb_d_refs: Vec<&[f32]> = nb_aligned_d.iter().map(|d| d.as_slice()).collect();
                let nb_tws: Vec<f32> = prepared.iter().map(|p| p.temporal_weight).collect();

                let mut fused = vec![0.0f32; n];
                let process_chunk = |y_start: usize, dst_chunk: &mut [f32]| {
                    let rows = dst_chunk.len() / w;
                    for ry in 0..rows {
                        let y = y_start + ry;
                        let row_px = y * w;
                        for x in 0..w {
                            let i = row_px + x;
                            let o = i * 4;
                            let ca = sanitize(src_copy[o + 3]).clamp(0.0, 1.0);
                            if ca <= MIN_ALPHA {
                                dst_chunk[ry * w + x] = 0.0;
                                continue;
                            }
                            let (cr, cg, cb) =
                                unpremul_rgb(src_copy[o], src_copy[o + 1], src_copy[o + 2], ca);
                            let cl = luma709(cr, cg, cb);
                            let cd = cur_global[i];

                            let mut w_sum = 1.0f32;
                            let mut d_sum = cd;

                            for k in 0..nb_px_refs.len() {
                                let nbuf = nb_px_refs[k];
                                let na = sanitize(nbuf[o + 3]).clamp(0.0, 1.0);
                                if na <= STAT_MIN_ALPHA {
                                    continue;
                                }
                                let (nr, ng, nb_c) =
                                    unpremul_rgb(nbuf[o], nbuf[o + 1], nbuf[o + 2], na);
                                let nl = luma709(nr, ng, nb_c);
                                let dl = (nl - cl).abs();
                                let dc = (nr - cr)
                                    .abs()
                                    .max((ng - cg).abs())
                                    .max((nb_c - cb).abs());
                                let da = (na - ca).abs();
                                let denom = 1.0f32.max(cl.max(nl));
                                let color_dist = dl.max(dc) / denom + 1.5 * da;
                                if color_dist >= threshold {
                                    continue;
                                }
                                let w_color = 1.0 - smoothstep(soft_lo, threshold, color_dist);
                                let nd = nb_d_refs[k][i];
                                let dd = nd - cd;
                                let w_depth = (-dd * dd * inv_2sig2).exp();
                                let wk = nb_tws[k] * w_color * w_depth;
                                w_sum += wk;
                                d_sum += wk * nd;
                            }

                            let avg = (d_sum / w_sum).clamp(0.0, 1.0);
                            dst_chunk[ry * w + x] = (cd * inv_str + avg * align_strength).clamp(0.0, 1.0);
                        }
                    }
                };

                if h >= PARALLEL_MIN_ROWS && n >= PARALLEL_MIN_PIXELS {
                    let threads = worker_count(h);
                    let rows_per_chunk = (h + threads - 1) / threads;
                    std::thread::scope(|scope| {
                        for (ci, chunk) in fused.chunks_mut(rows_per_chunk * w).enumerate() {
                            let y0 = ci * rows_per_chunk;
                            scope.spawn(move || process_chunk(y0, chunk));
                        }
                    });
                } else {
                    process_chunk(0, &mut fused);
                }
                fused
            }
        }
    } else {
        cur_d
    };

    // Optional edge-aware guided refinement using source luminance.
    let edge_refine = params.edge_refine.clamp(0.0, 1.0);
    if edge_refine > 0.001 && params.output_mode != OutputMode::DeflickerDiff {
        let mut luma = vec![0.0f32; n];
        for i in 0..n {
            let o = i * 4;
            let a = sanitize(src_copy[o + 3]).clamp(0.0, 1.0);
            let (r, g, b) = unpremul_rgb(src_copy[o], src_copy[o + 1], src_copy[o + 2], a);
            luma[i] = luma709(r, g, b).clamp(0.0, 1.0);
        }
        let guide_r = (w.max(h) as f32 * 0.012).round().clamp(2.0, 16.0) as usize;
        let refined = guided_filter(&luma, &depth_map, w, h, guide_r, 0.004);
        let inv = 1.0 - edge_refine;
        for i in 0..n {
            depth_map[i] = (depth_map[i] * inv + refined[i] * edge_refine).clamp(0.0, 1.0);
        }
    }

    // Optional spatial smoothing.
    let smooth_px = params.depth_smooth.max(0.0) * safe_scale(cur_meta.scale) as f32;
    if smooth_px > 0.05 && params.output_mode != OutputMode::DeflickerDiff {
        depth_map = smooth_depth(&depth_map, w, h, smooth_px);
    }

    // Grading (clip, gamma, invert) and final compositing.
    let far_clip = params.far_clip.clamp(0.0, 1.0);
    let near_clip = params.near_clip.clamp(0.0, 1.0);
    let span = if (near_clip - far_clip).abs() < 1e-4 {
        1e-4 * if near_clip >= far_clip { 1.0 } else { -1.0 }
    } else {
        near_clip - far_clip
    };
    let inv_gamma = 1.0 / params.gamma.clamp(0.1, 5.0);
    let inv_mix = 1.0 - mix;

    for i in 0..n {
        let o = i * 4;
        let orig_pr = sanitize(src_copy[o]);
        let orig_pg = sanitize(src_copy[o + 1]);
        let orig_pb = sanitize(src_copy[o + 2]);
        let orig_pa = sanitize(src_copy[o + 3]).clamp(0.0, 1.0);

        let (r, g, b) = match params.output_mode {
            OutputMode::DeflickerDiff => {
                let raw = raw_d.as_ref().map_or(depth_map[i], |rd| rd[i]);
                let v = ((depth_map[i] - raw).abs() * DIFF_GAIN).clamp(0.0, 1.0);
                (v, v, v)
            }
            _ => {
                let mut d = sanitize(depth_map[i]).clamp(0.0, 1.0);
                if params.preserve_alpha && orig_pa <= 1e-4 {
                    d = 0.0;
                } else {
                    d = ((d - far_clip) / span).clamp(0.0, 1.0);
                    if (inv_gamma - 1.0).abs() > 1e-4 {
                        d = d.powf(inv_gamma).clamp(0.0, 1.0);
                    }
                    if params.invert {
                        d = 1.0 - d;
                    }
                }
                match params.output_mode {
                    OutputMode::FalseColorTurbo => {
                        let c = turbo_colormap(d);
                        (c[0], c[1], c[2])
                    }
                    _ => (d, d, d),
                }
            }
        };

        let out_a = if params.preserve_alpha { orig_pa } else { 1.0 };
        let pr = r * out_a;
        let pg = g * out_a;
        let pb = b * out_a;

        pixels[o] = orig_pr * inv_mix + pr * mix;
        pixels[o + 1] = orig_pg * inv_mix + pg * mix;
        pixels[o + 2] = orig_pb * inv_mix + pb * mix;
        pixels[o + 3] = orig_pa * inv_mix + out_a * mix;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_gradient_frame(w: usize, h: usize, luma_gain: f32) -> Vec<f32> {
        let mut px = vec![0.0f32; w * h * 4];
        for y in 0..h {
            let gy = y as f32 / (h - 1).max(1) as f32;
            for x in 0..w {
                let o = (y * w + x) * 4;
                let v = (0.2 + 0.6 * gy) * luma_gain;
                px[o] = v;
                px[o + 1] = v * 0.95;
                px[o + 2] = (v * 0.85).clamp(0.0, 1.0);
                px[o + 3] = 1.0;
            }
        }
        px
    }

    fn meta(w: usize, h: usize) -> FrameMeta {
        FrameMeta {
            width: w,
            height: h,
            origin: [0.0, 0.0],
            scale: 1.0,
        }
    }

    #[test]
    fn mix_zero_is_bit_exact_identity() {
        let w = 24;
        let h = 24;
        let orig = solid_gradient_frame(w, h, 1.0);
        let mut px = orig.clone();
        let params = Params {
            backend: DepthBackend::BuiltinFast,
            mix: 0.0,
            ..Params::default()
        };
        render(&mut px, meta(w, h), &[], &params).unwrap();
        assert_eq!(px, orig);
    }

    #[test]
    fn affine_stab_reduces_temporal_std_by_over_60_percent() {
        // Synthesize 5 depth maps with alternating ±0.15 global offset flicker.
        let n = 64 * 64;
        let base: Vec<f32> = (0..n).map(|i| 0.3 + 0.4 * ((i as f32) / n as f32)).collect();
        let offsets = [0.0f32, 0.15, -0.15, 0.15, -0.15];
        let raw_frames: Vec<Vec<f32>> = offsets
            .iter()
            .map(|&off| base.iter().map(|&v| (v + off).clamp(0.0, 1.0)).collect())
            .collect();
        let rgba = vec![1.0f32; n * 4];

        let stats: Vec<(f64, f64)> = raw_frames
            .iter()
            .map(|d| robust_depth_stats(d, &rgba, 64, 64).unwrap())
            .collect();
        let mut stab_means = Vec::new();
        for t in 0..5 {
            let mut w_sum = 0.0;
            let mut m_sum = 0.0;
            let mut s_sum = 0.0;
            for k in 0..5 {
                let tw = if k == t {
                    1.0
                } else {
                    temporal_weight((k as f64) - (t as f64), 2)
                };
                w_sum += tw;
                m_sum += tw * stats[k].0;
                s_sum += tw * stats[k].1;
            }
            let tgt = (m_sum / w_sum, s_sum / w_sum);
            let st = apply_affine_stab(&raw_frames[t], stats[t], tgt, 1.0);
            stab_means.push(robust_depth_stats(&st, &rgba, 64, 64).unwrap().0);
        }

        let std_of = |xs: &[f64]| -> f64 {
            let m = xs.iter().copied().sum::<f64>() / xs.len() as f64;
            (xs.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / xs.len() as f64).sqrt()
        };
        let raw_means: Vec<f64> = stats.iter().map(|s| s.0).collect();
        let before = std_of(&raw_means);
        let after = std_of(&stab_means);
        assert!(
            after < before * 0.4,
            "expected >60% flicker reduction: before={before:.4}, after={after:.4}"
        );
    }

    #[test]
    fn scene_cut_guard_skips_unrelated_neighbor() {
        let w = 32;
        let h = 32;
        let cur = solid_gradient_frame(w, h, 0.2);
        let cut = vec![1.0f32; w * h * 4];
        assert!(frame_rgb_mad(&cur, &cut, w, h) > SCENE_CUT_MAD);

        let mut out_no_nb = cur.clone();
        let mut out_with_cut = cur.clone();
        let params = Params {
            backend: DepthBackend::BuiltinFast,
            deflicker_enable: true,
            deflicker_strength: 1.0,
            edge_refine: 0.0,
            ..Params::default()
        };
        let nb = NeighborFrame {
            offset_frames: 1.0,
            meta: meta(w, h),
            pixels: cut,
        };
        render(&mut out_no_nb, meta(w, h), &[], &params).unwrap();
        render(&mut out_with_cut, meta(w, h), &[nb], &params).unwrap();
        assert_eq!(out_no_nb, out_with_cut);
    }

    #[test]
    fn motion_adaptive_avoids_ghosting_moving_square() {
        let w = 48;
        let h = 32;
        let make_frame = |sq_x: usize| {
            let mut px = solid_gradient_frame(w, h, 0.3);
            for y in 10..22 {
                for x in sq_x..(sq_x + 8).min(w) {
                    let o = (y * w + x) * 4;
                    px[o] = 1.0;
                    px[o + 1] = 1.0;
                    px[o + 2] = 1.0;
                    px[o + 3] = 1.0;
                }
            }
            px
        };
        let cur = make_frame(24);
        let prev = make_frame(8);
        let mut out_no_nb = cur.clone();
        let mut out_motion = cur.clone();
        let params = Params {
            backend: DepthBackend::BuiltinFast,
            deflicker_enable: true,
            deflicker_mode: DeflickerMode::GlobalAndMotionAdaptive,
            deflicker_strength: 1.0,
            motion_threshold: 0.15,
            edge_refine: 0.0,
            ..Params::default()
        };
        let nb = NeighborFrame {
            offset_frames: -1.0,
            meta: meta(w, h),
            pixels: prev,
        };
        render(&mut out_no_nb, meta(w, h), &[], &params).unwrap();
        render(&mut out_motion, meta(w, h), &[nb], &params).unwrap();
        // Check region where the square USED to be (x=10..14, y=14..18) — should stay close to background.
        let idx = (16 * w + 12) * 4;
        let diff = (out_motion[idx] - out_no_nb[idx]).abs();
        assert!(diff < 0.05, "ghost trail detected at old square pos: diff={diff}");
    }

    #[test]
    fn turbo_and_invert_and_clip_work() {
        let c0 = turbo_colormap(0.0);
        let c1 = turbo_colormap(1.0);
        for ch in 0..3 {
            assert!((0.0..=1.0).contains(&c0[ch]));
            assert!((0.0..=1.0).contains(&c1[ch]));
        }
        assert!(c1[0] > c0[0]);

        let w = 24;
        let h = 24;
        let mut normal = solid_gradient_frame(w, h, 1.0);
        let mut inverted = normal.clone();
        let p_norm = Params {
            backend: DepthBackend::BuiltinFast,
            deflicker_enable: false,
            edge_refine: 0.0,
            ..Params::default()
        };
        let p_inv = Params {
            invert: true,
            ..p_norm.clone()
        };
        render(&mut normal, meta(w, h), &[], &p_norm).unwrap();
        render(&mut inverted, meta(w, h), &[], &p_inv).unwrap();
        for i in 0..w * h {
            let o = i * 4;
            assert!((normal[o] + inverted[o] - 1.0).abs() < 1e-4);
        }
    }
}
