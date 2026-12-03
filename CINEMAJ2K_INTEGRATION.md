# cinemaj2k JPEG 2000 编码

Linux x86-64 发行包在 `lib/` 内附带 CUDA 和 MUSA 编码库。打开 **编辑 → 首选项 → 常规 → JPEG 2000 编码器** 选择后端。默认是 OpenJPEG。CLI 可为单次执行指定同样的选项。

```bash
./run.sh dcpomatic2_cli --no-remote --j2k-encoder cuda make-dcp /path/to/project
./run.sh dcpomatic2_cli --no-remote --j2k-encoder musa make-dcp /path/to/project
```

| 后端 | 随包库 | 运行条件 |
| --- | --- | --- |
| NVIDIA CUDA | `libcinemaj2k-cuda.so`、`libcudart.so.12` | 兼容 CUDA 12.2 的 NVIDIA 驱动，编译目标为 SM 75/80/86/89/90，含 compute 90 PTX |
| 摩尔线程 MUSA | `libcinemaj2k-musa.so` | MTT S4000（`mp_22`）、兼容驱动与 MUSA Toolkit 的 `libmusart.so.4`。默认查找 `/usr/local/musa/lib`，也可用 `LD_LIBRARY_PATH` 指向运行库目录 |

GPU 选项用于本机重新编码的 2K 24/48 fps、4K 24 fps 帧。直接复用的 JPEG 2000、已有编码缓存和远程服务器分别按现有流程处理。测试新后端时，请用新项目或让项目重新编码。缺库、驱动不兼容、GPU 编码失败以及码流超限时会走 OpenJPEG。支持的 GPU 帧使用 PCRD，给 COM 标记预留空间，并检查输出的帧和分量字节数。

## 编译发行库

源码修订与构建工具如下。将两个 checkout 放在 `deps/`，从本仓库根目录运行命令。

| 上游 | 提交 | 工具链 |
| --- | --- | --- |
| [cinemaj2k-cuda](https://github.com/zhangzhangco/cinemaj2k-cuda) | `bf12f0797811cd0d458816197e52fceadcbccfbe` | CUDA 12.2、GCC 11 |
| [cinemaj2k-musa](https://github.com/zhangzhangco/cinemaj2k-musa) | `9f496e5ff13421ffbe0b30ea9efb3fe2dbad234f` | MUSA Toolkit 4.3.8、mcc 5.1.0 |

两个上游默认在部分 GPU 运行错误时终止进程。发行库应用随附补丁，将这些错误返回给 DCP-o-matic，供其回退到 OpenJPEG。

```bash
out="$PWD/platform/linux/cinemaj2k"
git -C deps/cinemaj2k-cuda apply "$out/cuda-runtime-fallback.patch"
git -C deps/cinemaj2k-musa apply "$out/musa-runtime-fallback.patch"

cuda=/usr/local/cuda-12.2
src=deps/cinemaj2k-cuda
flags=()
for arch in 75 80 86 89 90; do
  flags+=(-gencode arch=compute_${arch},code=sm_${arch})
done
"$cuda/bin/nvcc" -ccbin g++-11 -O3 "${flags[@]}" -gencode arch=compute_90,code=compute_90 \
  -I "$src/src" -I "$src/include" -Xcompiler -fPIC -Xlinker -rpath -Xlinker '$ORIGIN' \
  -shared "$src/src/cinemaj2k.cu" -o "$out/libcinemaj2k-cuda.so" -lcudart
cp -L "$cuda/lib64/libcudart.so.12" "$out/"

musa=/usr/local/musa
src=deps/cinemaj2k-musa
"$musa/bin/mcc" --musa-path="$musa" --gcc-toolchain=/usr -O3 -std=c++17 \
  -x musa --offload-arch=mp_22 -I "$src/src" -I "$src/include" -fPIC -shared \
  "$src/src/cinemaj2k.cu" -L "$musa/lib" -Wl,-rpath,/usr/local/musa/lib \
  -lmusart -o "$out/libcinemaj2k-musa.so"
strip --strip-unneeded "$out"/libcinemaj2k-*.so
```

`./waf install` 会安装这些库。直接从本地构建目录运行时，将上述三个 `.so` 文件复制到 `build/src/lib/`，与 `libdcpomatic2.so` 放在一起。
