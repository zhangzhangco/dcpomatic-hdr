# DCP-o-matic HDR Neural Pipeline
# 智能 HDR 电影打包系统

A specialized fork of [DCP-o-matic](https://dcpomatic.com/) embedding a **Neural SDR-to-HDR Conversion Pipeline** and a **self-developed GPU JPEG2000 encoder** ([cinemaj2k](https://github.com/zhangzhangco/cinemaj2k)).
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
③ JPEG2000 编码                                  deps/libdcp/src/j2k_transcode.cc
   ├─ GPU: cinemaj2k (CUDA, 自研 clean-room)     ← 新增，LIBDCP_cinemaJ2K=1 启用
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

- **Clean-room CUDA 实现** — 自研 EBCOT/MQ + 9/7 DWT + PCRD，不含 NVIDIA nvjpeg2k 反编译代码（MQ/上下文表源自 OpenJPEG BSD-2-Clause，见上游 NOTICE）。
- **DCI 合规输出** — 2K/4K、CPRL、单层、ICT、32×32 码块、precinct 256(128)、guard bits 按 profile 自动、DCI DCSS §4.3.3 整帧+分量字节限额。
- **可选 + 自动回退** — 编译开关 `--enable-cinemaj2k`，运行开关 `LIBDCP_cinemaJ2K=1`；GPU 不可用/编码失败自动回退 OpenJPEG，无 GPU 机器行为不变。
- **码率控制** — 默认固定量化步长 8（`LIBDCP_cinemaJ2K_STEP=N` 可调，体积优先推荐 12）；`LIBDCP_cinemaJ2K_PCRD=1` 切换 PCRD 目标码量模式；DCI 字节限额始终兜底。
- **实测** — 2K 编码核 ~8–16 ms/帧；真实素材端到端 `dcpverify` **通过**；step12 序列总量比 OpenJPEG 小 ~22%、峰值仅高 ~4%。

### HDR Packaging / HDR 打包

- **libdcp 补丁**（`libdcp_hdr_integration.patch`）— MXF 层注入 TransferCharacteristic = ST 2084，CPL 层写入 DCI HDR EOTF 扩展元数据。

---

## 🛠️ Usage Guide / 使用指南

### 1. Enable Neural Engine / 开启 HDR 引擎

1. 启动 **DCP-o-matic 2** → **Edit** → **Preferences** → **Neural HDR** 标签页。
2. 勾选 **Enable Neural HDR Processing**（可选 **Hue Lock**）。

> ✅ 底部状态栏应显示 "Neural Engine: Ready (GPU)"。

### 2. Enable GPU J2K Encoding / 开启 GPU J2K 编码（可选）

```bash
export LIBDCP_cinemaJ2K=1            # 启用 GPU 编码；未设置则纯 OpenJPEG
export LIBDCP_cinemaJ2K_STEP=12      # 可选：体积优先步长（默认 8 = 高画质）
```

构建与部署详见 **[cinemaJ2K_INTEGRATION.md](cinemaJ2K_INTEGRATION.md)**（上游锁定修订 `f6788b6`）。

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
| `src/lib/dcp_video.cc` | 帧编码入口（HDR 转换 → `dcp::compress_j2k`）|
| `libdcp_hdr_integration.patch` | libdcp HDR 元数据补丁（MXF TransferCharacteristic + CPL EOTF）|
| `libdcp_cinemaj2k_integration.patch` | libdcp GPU J2K 编码补丁（`deps/` 不入库，补丁随仓库走）|
| `cinemaJ2K_INTEGRATION.md` | GPU 编码器构建/运行/验证与步长扫描结论 |
| `export_onnx.py` / `infer_one.py` | 模型 PyTorch→ONNX 导出 / 单帧推理调试 |
| `neural_hdr.onnx(.data)` | 预训练模型（v4, Opset 17）|
| `deps/`（gitignored）| libdcp（打补丁）、onnxruntime、cinemaj2k（锁定 `f6788b6`）等本地依赖 |

## 🔗 Related / 关联项目

- **[cinemaj2k](https://github.com/zhangzhangco/cinemaj2k)** — 自研 GPU JPEG2000 编码库（本仓库 J2K 加速后端）
- **[DCP-o-matic](https://dcpomatic.com/)** — 上游开源 DCP 制作套件

---

**Author**: zhangxin
**Model**: Neural HDR v4 (Opset 17)
**GPU J2K**: cinemaj2k @ `f6788b6`（DCI 字节配额修复 + 回归测试）
**Base Project**: [dcpomatic.com](https://dcpomatic.com/)
