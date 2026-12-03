# DCP-o-matic HDR Neural Pipeline
# 智能 HDR 电影打包系统

A specialized fork of [DCP-o-matic](https://dcpomatic.com/) embedding a **Neural SDR-to-HDR Conversion Pipeline** and a **self-developed GPU JPEG2000 encoder** ([cinemaj2k-cuda](https://github.com/zhangzhangco/cinemaj2k-cuda) / [cinemaj2k-musa](https://github.com/zhangzhangco/cinemaj2k-musa)).
本项目基于 [DCP-o-matic](https://dcpomatic.com/) 深度定制，嵌入了 **SDR-to-HDR 神经网络转换流水线** 与 **自研 GPU JPEG2000 编码库 cinemaj2k**，覆盖从亮度重建到 DCI 合规打包的完整链路。

> **Goal**: Provide a low-cost, high-efficiency solution for creating DCI-compliant HDR Master DCPs.
> **目标**：为影院级 HDR 母版制作提供低成本、高效率的智能化解决方案。

---

## 🧭 Pipeline Overview / 流水线全貌

```
SDR 素材 (Rec.709)
   │
   ▼
① Neural HDR 引擎 (ONNX Runtime, CUDA)          src/lib/neural_hdr.cc
   受限增益 + 亮度掩膜 + Hue Lock 色相锁定
   │  输出绝对亮度 XYZ (cd/m²)
   ▼
② PQ 编码 (SMPTE ST 2084) → 12-bit X'Y'Z'        src/lib/dcp_video.cc
   │
   ▼
③ JPEG2000 编码                                  src/lib/dcp_video.cc
   ├─ GPU: cinemaj2k (NVIDIA CUDA / 摩尔线程 MUSA)
   └─ CPU: OpenJPEG (默认 / 自动回退)
   │  DCI 码流: CPRL / 单层 / ICT / 9/7 / 32×32 / precinct 256(128)
   ▼
④ MXF 封装 + HDR 元数据                          libdcp_hdr_integration.patch
   TransferCharacteristic = ST 2084, CPL EOTF 扩展元数据
   │
   ▼
HDR Master DCP (SMPTE, dcpverify 通过)
```

### ❓ Why this fork? / 为什么选择此版本？

**For Creators / 电影制作人**:
Bridge the gap between SDR budget and HDR quality. You don't need expensive color grading suites or dedicated HDR monitors; our Neural Engine handles the luminance reconstruction for you.
让 SDR 级的制作成本也能达到 HDR 质量。无需昂贵的调色软件或专业 HDR 监视器，内置的神经网络引擎将自动为您完成亮度重建。

**For Engineers / 技术人员**:
Zero-config deployment, native libdcp patches for DCI-compliant HDR MXF, and an optional GPU J2K encoder that removes the OpenJPEG single-tile CPU bottleneck.
零配置部署。底层 libdcp 补丁确保 HDR MXF 符合 DCI 标准；可选 GPU J2K 编码器消除 OpenJPEG 单 tile 无法多线程的 CPU 编码瓶颈（DCI 单 tile 下 OpenJPEG 40 线程几乎无加速，是 DCP 打包慢的根因）。

---

## 🚀 Key Features / 核心特性

### Neural HDR / 神经网络 HDR

- **Zero Config / 零配置** — 自动加载预训练模型（Neural HDR v4, Opset 17），无需 Python 环境。
- **GPU Acceleration / GPU 加速** — ONNX Runtime (CUDA) 深度集成，较 CPU 提速 20+ 倍，自动回退 CPU。
- **High Fidelity / 高保真** — 受限增益 + 暗部亮度掩膜 + **Hue Lock** 色相锁定，动态范围扩展时色彩零偏移（基于 ASC StEM2 SDR/HDR 映射结构论文先验）。
- **Standard Compliance / 标准兼容** — 自动应用 **SMPTE ST 2084 (PQ)** 曲线，输出绝对亮度 XYZ。

### GPU JPEG2000 Encoder / 自研 GPU J2K 编码（cinemaj2k）

- Linux x86-64 可在首选项选择 OpenJPEG、CUDA 或 MUSA。默认使用 OpenJPEG。
- GPU 后端以 PCRD 控制整帧码量，遵守项目目标码率及 DCI 字节限额。缺驱动、编码失败或输出不满足限制时回退 OpenJPEG。

### HDR Packaging / HDR 打包

- **libdcp 补丁**（`libdcp_hdr_integration.patch`）— MXF 层注入 TransferCharacteristic = ST 2084，CPL 层写入 DCI HDR EOTF 扩展元数据。

---

## 🛠️ Usage Guide / 使用指南

### 1. Enable Neural Engine / 开启 HDR 引擎

1. 启动 **DCP-o-matic 2** → **Edit** → **Preferences** → **Neural HDR** 标签页。
2. 勾选 **Enable Neural HDR Processing**（可选 **Hue Lock**）。

> ✅ 底部状态栏应显示 "Neural Engine: Ready (GPU)"。

### 2. Enable GPU J2K Encoding / 开启 GPU J2K 编码（可选）

在 Linux x86-64 版打开 **编辑 → 首选项 → 常规 → JPEG 2000 编码器**，选择 **cinemaj2k（NVIDIA CUDA）** 或 **cinemaj2k（摩尔线程 MUSA）**。该设置应用于本机重新编码的帧。

Linux x86-64 发行包附带两套编码库。CUDA 需要兼容的 NVIDIA 驱动，MUSA 需要摩尔线程驱动和 MUSA Toolkit 运行库。CLI 使用 `--j2k-encoder openjpeg|cuda|musa`。详见 [GitHub Releases](https://github.com/zhangzhangco/dcpomatic-hdr/releases/tag/latest) 和 [GPU 编码集成](CINEMAJ2K_INTEGRATION.md)。

RTX A6000 已验证 2K 和 4K 码流可由 OpenJPEG 解码，2K 测试 DCP 通过 `dcpverify`。MUSA 已完成构建和无驱动回退测试，MTT S4000 实机编码待验证。

### 3. Make HDR DCP / 制作 HDR DCP

1. 新建 Film 项目，拖入 SDR 视频源（Rec.709）。
2. **Jobs** → **Make DCP**。命令行亦可：`dcpomatic2_create` + `dcpomatic2_cli make-dcp`。

> 💡 预览画面偏暗/低对比属正常：PQ 信号在 SDR 屏幕上的固有特性。

---

## ⚙️ Validation / 验证

```bash
# 1. HDR 元数据 / HDR metadata
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$(pwd)/deps/onnxruntime/lib
./deps/asdcplib/src/.libs/asdcp-info -d <DCP_Video_MXF> | grep "Transfer"
# 预期: Transfer Characteristic: SMPTE ST 2084

# 2. 整包合规校验 / Full DCP verification（GPU 编码输出实测通过）
dcpverify <DCP_DIRECTORY>
# 预期: DCP verified OK
```

---

## 📂 Repository Layout / 仓库结构

| 路径 | 说明 |
|---|---|
| `src/lib/neural_hdr.{h,cc}` | Neural HDR 引擎（ONNX 推理、增益/掩膜/Hue Lock、XYZ 输出）|
| `src/lib/dcp_video.cc` | 帧编码入口（HDR 转换 → JPEG 2000 后端）|
| `libdcp_hdr_integration.patch` | libdcp HDR 元数据补丁（MXF TransferCharacteristic + CPL EOTF）|
| `src/lib/cinemaj2k_encoder.cc` | CUDA / MUSA 动态加载与 GPU 码流检查|
| `CINEMAJ2K_INTEGRATION.md` | GPU 编码器使用与构建 |
| `export_onnx.py` / `infer_one.py` | 模型 PyTorch→ONNX 导出 / 单帧推理调试 |
| `neural_hdr.onnx(.data)` | 预训练模型（v4, Opset 17）|
| `deps/`（gitignored）| libdcp（打补丁）、onnxruntime、cinemaj2k 等本地依赖 |

## 🔗 Related / 关联项目

- **[cinemaj2k-cuda](https://github.com/zhangzhangco/cinemaj2k-cuda) / [cinemaj2k-musa](https://github.com/zhangzhangco/cinemaj2k-musa)** — 自研 GPU JPEG2000 编码库（本仓库 J2K 加速后端）
- **[DCP-o-matic](https://dcpomatic.com/)** — 上游开源 DCP 制作套件

---

**Author**: zhangxin
**Model**: Neural HDR v4 (Opset 17)
**Base Project**: [dcpomatic.com](https://dcpomatic.com/)
