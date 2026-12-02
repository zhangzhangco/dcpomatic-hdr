# cinemaj2k GPU JPEG2000 编码集成

把自研 GPU JPEG2000 编码库 **[cinemaj2k](https://github.com/zhangzhangco/cinemaj2k)**（CUDA）
接入 DCP-o-matic 的 J2K 编码路径，作为 OpenJPEG CPU 编码的可选加速后端。

> **上游锁定修订**：`f6788b69d48670dbe992e24ba2022b18e15e9427`
> （`fix(rate): honour caller PCRD budget below DCI cap; keep component limits`）。
> `deps/cinemaj2k` 已 checkout 到此修订；构建步骤中的 clone 后应 `git checkout f6788b6`。

- 神经网络 HDR 流水线输出绝对亮度 X'Y'Z' → PQ → **J2K 压缩** 这一步，
  原来走 libdcp 内的 OpenJPEG（CPU，单 tile 无法多线程，是 DCP 打包慢的根因）。
- 本集成在 `dcp::compress_j2k()` 内增加 GPU 分支：命中则用 cinemaj2k 编码，
  否则**自动回退 OpenJPEG**，不影响无 GPU / 无驱动的机器。

## 设计要点

| 项 | 说明 |
|---|---|
| 接入点 | `deps/libdcp/src/j2k_transcode.cc` 的 `dcp::compress_j2k()` |
| 编译开关 | libdcp `./waf configure --enable-cinemaj2k`（定义 `LIBDCP_HAVE_cinemaJ2K`）|
| 运行开关 | 环境变量 `LIBDCP_cinemaJ2K=1` 启用；未设置或非 1 时走 OpenJPEG |
| 失败回退 | GPU 创建/编码失败、码流为空 → 返回 false，调用方继续用 OpenJPEG |
| 线程安全 | DCP-o-matic 多 CPU 编码线程都会进 `compress_j2k`；用全局 mutex 串行化 cinemaj2k 调用 |
| 上下文复用 | 按 (宽,高,分辨率数) 缓存持久 CUDA 上下文，跨帧复用 GPU 缓冲 |
| 像素转换 | `OpenJPEGImage` 的 int32 平面（12-bit）→ cinemaj2k 的 3×uint16 平面 |
| 码率控制 | **默认固定量化步长**（`quality_mode=1`，step=8），DCI 字节限额兜底；`LIBDCP_cinemaJ2K_STEP=N` 调步长，`LIBDCP_cinemaJ2K_PCRD=1` 改用 PCRD 目标码量=`max_cs_size` |
| COM 注释 | cinemaj2k 不产 COM 段；在首个 SOT 前插入 `0xFF64` COM 携带 comment（asdcplib 要求非空）|

## 构建步骤

```sh
# 1. 拉取并编译 cinemaj2k（本机 RTX A6000 = sm_86, CUDA 12.2）
git clone https://github.com/zhangzhangco/cinemaj2k.git deps/cinemaj2k
cd deps/cinemaj2k
git checkout f6788b69d48670dbe992e24ba2022b18e15e9427   # 锁定上游修订
make CUDA=/usr/local/cuda-12.2 ARCH=sm_86        # -> libcinemaj2k.so
cd ../..

# 2. 应用 libdcp 集成补丁（deps/ 被 gitignore，补丁随主仓库入库）
cd deps/libdcp
git apply ../../libdcp_cinemaj2k_integration.patch

# 3. 重新配置 + 编译 + 安装 libdcp 到 local_target
export PKG_CONFIG_PATH=$PWD/../../local_target/lib/pkgconfig:$PKG_CONFIG_PATH
./waf configure --prefix=$(cd ../.. && pwd)/local_target --enable-debug \
    --enable-cinemaj2k --cinemaj2k-path=$(cd ../cinemaj2k && pwd)
./waf build -j40
./waf install
cd ../..

# 4. 把 .so 部署到 local_target/lib（与 libdcp 同目录），并设自包含 RUNPATH
cp deps/cinemaj2k/libcinemaj2k.so local_target/lib/
patchelf --set-rpath '$ORIGIN:/usr/local/cuda-12.2/lib64:/usr/local/cuda/lib64' \
    local_target/lib/libcinemaj2k.so
patchelf --set-rpath '$ORIGIN:'"$PWD"'/deps/cinemaj2k' local_target/lib/libdcp-1.0.so

# 5. 重新编译 DCP-o-matic 主程序（链接已更新的 libdcp）
export PKG_CONFIG_PATH=$PWD/local_target/lib/pkgconfig:$PKG_CONFIG_PATH
./waf build -j40
```

> `$ORIGIN` 让 libdcp 在自身目录找到 `libcinemaj2k.so`，后者再经 RUNPATH 找到
> CUDA 运行库；**无需设置 `LD_LIBRARY_PATH` 即可加载 GPU 编码链**。
> 开发态运行主程序仍需 `LD_LIBRARY_PATH` 含 `build/src/lib:build/src/wx:local_target/lib`
> （这是 DCP-o-matic 未安装时的常规要求，与本集成无关）。

## 运行

```sh
export LD_LIBRARY_PATH=$PWD/local_target/lib:$PWD/deps/cinemaj2k:/usr/local/cuda-12.2/lib64:$LD_LIBRARY_PATH
LIBDCP_cinemaJ2K=1 <dcpomatic / 你的编码程序>
```

不设 `LIBDCP_cinemaJ2K=1` 时行为与原版完全一致（纯 OpenJPEG）。

## 本机验证（2026-11-28，RTX A6000 / CUDA 12.2）

### 单元级（`dcp::compress_j2k()`，2048×858 渐变帧，250 Mb/s @24fps）

| 路径 | 每帧字节 | 每帧耗时 | 吞吐 |
|---|---|---|---|
| GPU（cinemaj2k）| 6746 B | ~69 ms* | ~14 fps* |
| CPU（OpenJPEG，debug 构建）| 12478 B | ~210 ms | ~4.8 fps |

\* 含每帧重建测试图 + int32→uint16 拷贝开销；cinemaj2k 纯编码核约 8 ms（见库内 `C2K_TIME`）。

### 端到端（真实 DCP：Stem_24f.mov → 1998×1080 2K SMPTE OV，24 帧）

- `dcpomatic2_create` + `dcpomatic2_cli make-dcp`，`LIBDCP_cinemaJ2K=1` 走 GPU。
- **`dcpverify` 结果：DCP verified OK**（默认 step=8 无 warning；早期 PCRD 模式有码率接近上限 warning）。
- GPU 纯编码核 ~16 ms/帧（`C2K_TIME`）。

#### 固定量化步长扫描（同一原始素材，与 OpenJPEG 同画质比总码量）

| 编码 | 序列总字节 | 逐帧峰值 | 平均 PSNR* |
|---|---|---|---|
| **CPU OpenJPEG** | **12.27 MB** | 520848 B | 参考 |
| GPU step4 | 28.58 MB | 1298326 B | — |
| GPU step8（默认）| 15.72 MB | 821649 B | 52.2 dB |
| **GPU step12** | **9.52 MB** | 541419 B | 48.8 dB |
| GPU step16 | 5.96 MB | 389749 B | 47.4 dB |

\* PSNR 以 OpenJPEG 解码结果为参考（同源原始帧）。step12 序列总量低于 CPU、峰值相近，
`dcpverify` 通过；step8 画质更高但体积偏大。**推荐 step12 作为体积贴近 OpenJPEG 的起点**，
按素材再微调。

> 注意：早期单帧对照（GPU 1.29 MB vs CPU 0.51 MB）是 PCRD 把每帧填到上限所致，
> 且 standalone 扫描误用了 OpenJPEG 已解码（已平滑）的帧作输入，体积偏小、不可直接比。
> 上表为 DCP 级、原始 XYZ 输入的正确对照。

### DCI 合规性（`opj_dump` + 原始 COD/SIZ/QCD 解析）
- 2K：Rsiz=3、CPRL、单层、MCT=1、6 级、码块 32×32、cblksty=0、9/7、guard=1、precinct 256(128)、SOP/EPH=0
- 4K：Rsiz=4、7 级、guard=2、TLM+POC 齐全、整帧 ≤1302083 B 限额
- COM 注释 "libdcp" 正确插入于首个 SOT 前；OpenJPEG 解码成功

## 已知限制

- 等码率画质仍略逊 nvJPEG2000（cinemaj2k 默认量化分配未做合成范数加权，见其 README）。
- 4K 单上下文逐帧 ≤41.67 ms 尚未稳定证明；多上下文序列吞吐可达 24 fps。
- 当前用全局 mutex 串行化 GPU 编码；如需多上下文并发可后续按线程分配独立 ctx。
- 仅覆盖 `compress_j2k` 编码路径；解码仍走 OpenJPEG。
- 固定步长的最优值随素材而变；step12 在本测试片段贴近 OpenJPEG 体积，其它素材需重扫。

## 上游库改动（cinemaj2k）

`src/cinemaj2k.cu` 的 DCI 限额处理：开启 `dci_rate_limit=1` 时，原来直接用 DCI 整帧上限
覆盖调用方给定的目标码量；现改为 **取用户 PCRD 目标码量与 DCI 整帧限额的较小值**（目标码量为 0 时沿用 DCI 限额），
分量限额保留。这样固定步长 / 低码量编码不会被抬到满 DCI 限额。已同步到 canonical 仓库
`/home/zhangxin/cinema2k-gpu`（origin 同为 zhangzhangco/cinemaj2k）。
