# mos_深度图 / mos_depthmap

独立的 EffectCraft 单目深度图生成插件，分类为 **MOS 视效**（`MOS VFX`），插件 ID 为 `mos.depthmap`，协议为 `Apache-2.0`。

## 特性

- **三档深度后端**：
  - **AI 平衡（Small · 较快）**：自动发现并调用本地 `depth_anything_v2_small.onnx`（~95 MB，速度与质量均衡）。
  - **AI 增强（Base · 更精细）**：自动发现并调用本地 `depth_anything_v2_base.onnx`（~371 MB，参数量约 4×，边缘和层次更精细）。
  - **内置快速（无 AI）**：零依赖多线索单目深度估算回退。
- **16 槽 LRU 帧缓存**：AI ONNX 与内置回退均带 LRU 缓存，连续视频帧启用时序去闪烁时自动复用相邻帧深度推理结果，避免重复推理。
- **内置两阶段时序去闪烁**（基于 API 2 `input_at`）：
  1. **切镜保护**：采样对比相邻帧全局 RGB 平均绝对差，硬切镜头自动跳过，避免跨镜串帧。
  2. **Stage A — 全局稳像**：基于 15% 截尾均值/标准差做时间高斯加权的仿射对齐，抑制帧间整体深度呼吸与亮度抖动。
  3. **Stage B — 运动自适应双边融合**：结合颜色/亮度/Alpha 差异与深度差异做双边加权融合，静态区域更稳，运动边缘不留重影。
- **边缘细化与调校**：支持引导滤波边缘细化、空间高斯平滑、远/近裁剪、伽马、反转深度。
- **输出模式**：灰度深度、伪彩色（Turbo）、去闪烁差异预览（8× 放大）。

## 模型自动发现顺序

当 `model_path` 留空时，按以下顺序查找对应模型文件（Small：`depth_anything_v2_small.onnx`，Base：`depth_anything_v2_base.onnx`；若仅安装其中一个则自动互为回退）：

1. 环境变量 `MOS_DEPTH_MODEL` / `MOS_DEPTH_MODEL_BASE`
2. `<helper_dir>/../models/` 与 `<helper_dir>/models/`
3. `$EFFECTCRAFT_HELPER_STATE_DIR/models/`
4. `EffectCraftData/models/`
5. `vfx/mos_光影重构/models/`

若未找到模型或 Python/ONNX 运行时，插件会自动无感回退到内置快速后端。

## 构建与测试

```bash
cd helper
cargo test --offline
cargo build --release --offline
```

编译产物位于 `dist/effectcraft-helper-mos-depthmap`。

```bash
python3 tools/test_helper.py
```

## 目录结构

- `helper/src/onnx_depth.rs` — `MDP1` 协议常驻 worker 客户端与 16 槽 LRU 缓存
- `helper/src/depth.rs` — ONNX / 内置多线索后端调度、引导滤波与空间平滑
- `helper/src/engine.rs` — 纯 Rust 两阶段时序去闪烁、Turbo 色带与合成核心（与协议层解耦）
- `helper/src/manifest.rs` — API 2 manifest 与参数扁平化解析
- `helper/src/i18n.json` / `helper/src/lang.rs` — 中英双语本地化
- `helper/src/main.rs` — EffectCraft 外部助手协议壳与 `input_at` 回调循环
- `tools/test_helper.py` — 协议 + AI ONNX + 多帧 `input_at` 去闪烁端到端测试
