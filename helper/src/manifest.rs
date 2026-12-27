// SPDX-License-Identifier: Apache-2.0
// Copyright (C) 2026 MOSSLS

//! EffectCraft API 2 manifest and flat-parameter decoding for `mos.depthmap`.

use crate::engine::{DeflickerMode, DepthBackend, OutputMode, Params};
use serde_json::{json, Value};

pub const EFFECT_ID: &str = "mos.depthmap";
pub const HELPER_VERSION: &str = "1.1.0";

// Flat parameter indices (must match `manifest()` declaration order).
// Note: `model_path` is type `text`, so it occupies 0 flat slots and lives at `texts[0]`.
pub const IDX_BACKEND: usize = 0;
// text: model_path -> texts[0]
pub const IDX_DEFLICKER_ENABLE: usize = 1;
pub const IDX_DEFLICKER_MODE: usize = 2;
pub const IDX_TEMPORAL_WINDOW: usize = 3;
pub const IDX_DEFLICKER_STRENGTH: usize = 4;
pub const IDX_MOTION_THRESHOLD: usize = 5;
pub const IDX_EDGE_REFINE: usize = 6;
pub const IDX_DEPTH_SMOOTH: usize = 7;
pub const IDX_FAR_CLIP: usize = 8;
pub const IDX_NEAR_CLIP: usize = 9;
pub const IDX_GAMMA: usize = 10;
pub const IDX_INVERT: usize = 11;
pub const IDX_OUTPUT_MODE: usize = 12;
pub const IDX_PRESERVE_ALPHA: usize = 13;
pub const IDX_MIX: usize = 14;

#[cfg(test)]
pub const FLAT_LEN: usize = 15;

pub fn manifest() -> Value {
    json!({
        "api": 2,
        "id": EFFECT_ID,
        "name": "mos_深度图",
        "category": "MOS 视效",
        "version": HELPER_VERSION,
        "author": "MOSSLS",
        "description": "独立 AI 单目深度图生成插件：支持 Depth Anything V2 Small（平衡/较快）与 Base（增强/更精细）双模型 (Apache-2.0)，自带 LRU 帧缓存与两阶段时序去闪烁（全局均值/方差稳像 + 运动自适应双边融合 + 切镜保护），支持引导滤波边缘细化、黑白裁剪、伽马、反转及 Turbo 伪彩色输出。",
        "params": [
            {
                "id": "backend",
                "name": "深度后端",
                "group": "深度引擎",
                "type": "popup",
                "options": ["AI 平衡（Small · 较快）", "AI 增强（Base · 更精细）", "内置快速（无 AI）"],
                "default": 0
            },
            {
                "id": "model_path",
                "name": "ONNX 模型路径 (留空自动用内置)",
                "group": "深度引擎",
                "type": "text",
                "default": ""
            },
            {
                "id": "deflicker_enable",
                "name": "启用去闪烁",
                "group": "时序去闪烁",
                "type": "checkbox",
                "default": true
            },
            {
                "id": "deflicker_mode",
                "name": "去闪烁模式",
                "group": "时序去闪烁",
                "type": "popup",
                "options": ["仅全局稳像", "全局 + 运动自适应"],
                "default": 1
            },
            {
                "id": "temporal_window",
                "name": "时间窗口 (帧)",
                "group": "时序去闪烁",
                "type": "slider",
                "default": 2,
                "min": 1,
                "max": 4,
                "sliderMin": 1,
                "sliderMax": 4,
                "integer": true
            },
            {
                "id": "deflicker_strength",
                "name": "去闪烁强度 %",
                "group": "时序去闪烁",
                "type": "slider",
                "default": 80.0,
                "min": 0.0,
                "max": 100.0,
                "sliderMin": 0.0,
                "sliderMax": 100.0,
                "decimals": 1
            },
            {
                "id": "motion_threshold",
                "name": "运动保护阈值",
                "group": "时序去闪烁",
                "type": "slider",
                "default": 0.20,
                "min": 0.01,
                "max": 1.0,
                "sliderMin": 0.02,
                "sliderMax": 0.60,
                "decimals": 2
            },
            {
                "id": "edge_refine",
                "name": "边缘细化 %",
                "group": "优化与调校",
                "type": "slider",
                "default": 35.0,
                "min": 0.0,
                "max": 100.0,
                "sliderMin": 0.0,
                "sliderMax": 100.0,
                "decimals": 1
            },
            {
                "id": "depth_smooth",
                "name": "空间平滑 px",
                "group": "优化与调校",
                "type": "slider",
                "default": 0.0,
                "min": 0.0,
                "max": 40.0,
                "sliderMin": 0.0,
                "sliderMax": 12.0,
                "decimals": 1
            },
            {
                "id": "far_clip",
                "name": "远端黑场裁剪",
                "group": "优化与调校",
                "type": "slider",
                "default": 0.0,
                "min": 0.0,
                "max": 1.0,
                "sliderMin": 0.0,
                "sliderMax": 1.0,
                "decimals": 3
            },
            {
                "id": "near_clip",
                "name": "近端白场裁剪",
                "group": "优化与调校",
                "type": "slider",
                "default": 1.0,
                "min": 0.0,
                "max": 1.0,
                "sliderMin": 0.0,
                "sliderMax": 1.0,
                "decimals": 3
            },
            {
                "id": "gamma",
                "name": "深度伽马",
                "group": "优化与调校",
                "type": "slider",
                "default": 1.0,
                "min": 0.1,
                "max": 5.0,
                "sliderMin": 0.25,
                "sliderMax": 3.0,
                "decimals": 2
            },
            {
                "id": "invert",
                "name": "反转深度",
                "group": "优化与调校",
                "type": "checkbox",
                "default": false
            },
            {
                "id": "output_mode",
                "name": "输出模式",
                "group": "输出",
                "type": "popup",
                "options": ["灰度深度", "伪彩色 (Turbo)", "去闪烁差异预览"],
                "default": 0
            },
            {
                "id": "preserve_alpha",
                "name": "保留 Alpha",
                "group": "输出",
                "type": "checkbox",
                "default": true
            },
            {
                "id": "mix",
                "name": "混合 %",
                "group": "输出",
                "type": "slider",
                "default": 100.0,
                "min": 0.0,
                "max": 100.0,
                "sliderMin": 0.0,
                "sliderMax": 100.0,
                "decimals": 1
            }
        ]
    })
}

#[inline]
fn get_f32(flat: &[f64], idx: usize, default: f32) -> f32 {
    flat.get(idx)
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| v as f32)
        .unwrap_or(default)
}

#[inline]
fn get_bool(flat: &[f64], idx: usize, default: bool) -> bool {
    flat.get(idx)
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| v >= 0.5)
        .unwrap_or(default)
}

#[inline]
fn get_idx(flat: &[f64], idx: usize, default: i32) -> i32 {
    flat.get(idx)
        .copied()
        .filter(|v| v.is_finite())
        .map(|v| v.round() as i32)
        .unwrap_or(default)
}

pub fn parse_params(
    flat: &[f64],
    texts: &[String],
    _origin: [f64; 2],
    _layer_size: [f64; 2],
    _scale: f64,
) -> Params {
    let d = Params::default();
    Params {
        backend: DepthBackend::from_index(get_idx(flat, IDX_BACKEND, d.backend as i32)),
        model_path: texts.first().cloned().unwrap_or_default(),
        deflicker_enable: get_bool(flat, IDX_DEFLICKER_ENABLE, d.deflicker_enable),
        deflicker_mode: DeflickerMode::from_index(get_idx(
            flat,
            IDX_DEFLICKER_MODE,
            d.deflicker_mode as i32,
        )),
        temporal_window: get_idx(flat, IDX_TEMPORAL_WINDOW, d.temporal_window as i32).clamp(1, 4)
            as u32,
        deflicker_strength: (get_f32(flat, IDX_DEFLICKER_STRENGTH, d.deflicker_strength * 100.0)
            / 100.0)
            .clamp(0.0, 1.0),
        motion_threshold: get_f32(flat, IDX_MOTION_THRESHOLD, d.motion_threshold).clamp(0.01, 1.0),
        edge_refine: (get_f32(flat, IDX_EDGE_REFINE, d.edge_refine * 100.0) / 100.0).clamp(0.0, 1.0),
        depth_smooth: get_f32(flat, IDX_DEPTH_SMOOTH, d.depth_smooth).clamp(0.0, 40.0),
        far_clip: get_f32(flat, IDX_FAR_CLIP, d.far_clip).clamp(0.0, 1.0),
        near_clip: get_f32(flat, IDX_NEAR_CLIP, d.near_clip).clamp(0.0, 1.0),
        gamma: get_f32(flat, IDX_GAMMA, d.gamma).clamp(0.1, 5.0),
        invert: get_bool(flat, IDX_INVERT, d.invert),
        output_mode: OutputMode::from_index(get_idx(flat, IDX_OUTPUT_MODE, d.output_mode as i32)),
        preserve_alpha: get_bool(flat, IDX_PRESERVE_ALPHA, d.preserve_alpha),
        mix: (get_f32(flat, IDX_MIX, d.mix * 100.0) / 100.0).clamp(0.0, 1.0),
    }
}

pub fn padding_from_flat(flat: &[f64], scale: f64) -> u32 {
    let params = parse_params(flat, &[], [0.0, 0.0], [0.0, 0.0], scale);
    crate::engine::padding(&params, scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_sliders_popups_and_flat_len_are_valid() {
        let m = manifest();
        assert_eq!(m["api"], 2);
        assert_eq!(m["id"], EFFECT_ID);
        assert_eq!(m["category"], "MOS 视效");
        let params = m["params"].as_array().unwrap();
        let mut flat_count = 0usize;
        for p in params {
            match p["type"].as_str().unwrap() {
                "text" => {}
                "slider" => {
                    flat_count += 1;
                    let min = p["min"].as_f64().unwrap();
                    let def = p["default"].as_f64().unwrap();
                    let max = p["max"].as_f64().unwrap();
                    assert!(min <= def && def <= max, "bad slider range on {}", p["id"]);
                    if let (Some(smin), Some(smax)) = (
                        p.get("sliderMin").and_then(|v| v.as_f64()),
                        p.get("sliderMax").and_then(|v| v.as_f64()),
                    ) {
                        assert!(smin <= smax, "bad sliderMin/Max on {}", p["id"]);
                    }
                }
                "popup" => {
                    flat_count += 1;
                    let opts = p["options"].as_array().unwrap();
                    let def = p["default"].as_u64().unwrap() as usize;
                    assert!(def < opts.len(), "bad popup default on {}", p["id"]);
                }
                "checkbox" => {
                    flat_count += 1;
                }
                other => panic!("unexpected param type {other} on {}", p["id"]),
            }
        }
        assert_eq!(flat_count, FLAT_LEN);
    }

    #[test]
    fn parse_params_reads_model_path_and_normalizes_percent() {
        let flat = [
            2.0,  // backend: BuiltinFast
            1.0,  // deflicker_enable
            0.0,  // deflicker_mode: GlobalOnly
            3.0,  // temporal_window
            50.0, // deflicker_strength %
            0.35, // motion_threshold
            25.0, // edge_refine %
            2.0,  // depth_smooth
            0.1,  // far_clip
            0.9,  // near_clip
            1.5,  // gamma
            1.0,  // invert
            1.0,  // output_mode: Turbo
            0.0,  // preserve_alpha
            75.0, // mix %
        ];
        let texts = vec!["custom/model.onnx".to_owned()];
        let p = parse_params(&flat, &texts, [0.0, 0.0], [100.0, 100.0], 1.0);
        assert_eq!(p.backend, DepthBackend::BuiltinFast);
        let mut flat_base = flat;
        flat_base[0] = 1.0;
        let p_base = parse_params(&flat_base, &texts, [0.0, 0.0], [100.0, 100.0], 1.0);
        assert_eq!(p_base.backend, DepthBackend::AiBase);
        assert_eq!(p.model_path, "custom/model.onnx");
        assert!(p.deflicker_enable);
        assert_eq!(p.deflicker_mode, DeflickerMode::GlobalOnly);
        assert_eq!(p.temporal_window, 3);
        assert!((p.deflicker_strength - 0.5).abs() < 1e-6);
        assert!((p.edge_refine - 0.25).abs() < 1e-6);
        assert!(p.invert);
        assert_eq!(p.output_mode, OutputMode::FalseColorTurbo);
        assert!(!p.preserve_alpha);
        assert!((p.mix - 0.75).abs() < 1e-6);
    }
}
