# 固定上游版本：H20 构建与复现

状态：2026-10-23 已从 [sources.json](../../case_studies/sources.json) 指定的 commit 构建 DeepGEMM 和 FlashAttention-3，运行 H20 正确性、memcheck 与计时。结果见[报告](../../case_studies/h20-reproduction.md)。本目录不代表已验证从空白操作系统安装 CUDA/PyTorch。

基础环境沿用[环境快照](https://github.com/ZhengWG/GPU_Kernels_Learning/blob/f850257f6b100241d1d9c6bda51bfcc00ace21a6/results/h20-2026-10-23/environment.json)。需要 GCC 13.3/C++20 `<format>`、CUDA 13.0.48、PyTorch 2.14.1+cu130、pip、setuptools、wheel、packaging 与 ninja。DeepGEMM 首次构建缺少 `elfutils/libdwfl.h`；在本次独立容器通过 `apt-get update` 和 `apt-get install -y --no-install-recommends libdw-dev` 补齐，再构建成功，原始失败与修复日志均保留。

## 拉取与构建

以下命令在 Linux GPU 环境运行；`/workspace` 为本次使用路径，可换成自己的工作目录。不要在上游源码目录运行验证脚本，避免未安装的源码包覆盖 `--target` 中已构建的包。

```bash
mkdir -p /workspace/upstream/DeepGEMM /workspace/upstream/flash-attention
git -C /workspace/upstream/DeepGEMM init
git -C /workspace/upstream/DeepGEMM remote add origin https://github.com/deepseek-ai/DeepGEMM.git
git -C /workspace/upstream/DeepGEMM fetch --depth=1 origin 057ca5964aae0879ff2e0eb71ee05a3cb0ba3df7
git -C /workspace/upstream/DeepGEMM checkout FETCH_HEAD
git -C /workspace/upstream/DeepGEMM submodule update --init --recursive --depth 1

git -C /workspace/upstream/flash-attention init
git -C /workspace/upstream/flash-attention remote add origin https://github.com/Dao-AILab/flash-attention.git
git -C /workspace/upstream/flash-attention fetch --depth=1 origin 94e22c906678e5483fa0e9e24d8e787bc2c0ed4c
git -C /workspace/upstream/flash-attention checkout FETCH_HEAD
git -C /workspace/upstream/flash-attention submodule update --init --depth 1 csrc/cutlass
```

回到本仓库根目录，使用空的目标目录构建，不覆盖基础环境预装包：

```bash
python3 environments/upstream-h20/build.py deepgemm /workspace/upstream/DeepGEMM /workspace/upstream-env/deepgemm --log-dir results/local
python3 environments/upstream-h20/build.py flash3 /workspace/upstream/flash-attention /workspace/upstream-env/flash3-split --log-dir results/local
```

[`build.py`](build.py) 校验 commit、强制源码构建，使用 `pip --no-build-isolation --no-deps --target`，保存命令、实际 flags 与退出码。DeepGEMM 构建最大并行度 1，Flash3 为 2。Flash3 本次只构建 SM90、head dimension 64 的 FP16/BF16 前向和 split；backward、varlen、paged/append KV、local、softcap、FP8、cluster 与其他 head dimension 在构建时禁用。该范围是本次可复现的构建选择，不是上游库能力的完整范围。不要将这些环境变量与其他残留的 `FLASH_ATTENTION_*` 编译开关混用。

## 在本仓库根目录验证

```bash
PYTHONPATH=/workspace/upstream-env/deepgemm DG_JIT_CACHE_DIR=/workspace/deepgemm-cache DG_JIT_DEBUG=1 GKL_BASE_COMMIT=$(git rev-parse HEAD) python3 -m tools.reproduce_upstream --project deepgemm --checkout /workspace/upstream/DeepGEMM --installation /workspace/upstream-env/deepgemm --jit-cache /workspace/deepgemm-cache --output results/local/deepgemm.json
PYTHONPATH=/workspace/upstream-env/flash3-split GKL_BASE_COMMIT=$(git rev-parse HEAD) python3 -m tools.reproduce_upstream --project flash3 --checkout /workspace/upstream/flash-attention --installation /workspace/upstream-env/flash3-split --output results/local/flash3.json
```

内存检查单独运行，`--check-only` 不计时：

```bash
PYTHONPATH=/workspace/upstream-env/deepgemm DG_JIT_CACHE_DIR=/workspace/deepgemm-cache compute-sanitizer --tool memcheck --error-exitcode 1 python3 -m tools.reproduce_upstream --project deepgemm --checkout /workspace/upstream/DeepGEMM --installation /workspace/upstream-env/deepgemm --check-only --output results/local/deepgemm-memcheck.json
PYTHONPATH=/workspace/upstream-env/flash3-split compute-sanitizer --tool memcheck --error-exitcode 1 python3 -m tools.reproduce_upstream --project flash3 --checkout /workspace/upstream/flash-attention --installation /workspace/upstream-env/flash3-split --check-only --output results/local/flash3-memcheck.json
```

脚本检查源码 commit、已审阅文件摘要、tracked source 无改动及实际 import 路径，记录子模块版本和加载的 `.so` 摘要。DeepGEMM debug 的最后一批 PTX/SASS 可能在进程退出时才写完；完整指令检查应在进程退出后进行，本次另存 `deepgemm-instructions.json`。构建生成的未跟踪文件写入状态记录，不视为上游源码补丁。

上游源码和编译二进制不入本仓库；许可证保留在原 checkout。引用 DeepGEMM 的量化辅助函数直接从固定安装版本 import，没有把上游实现复制进课程代码。
