# H20 收尾验证：低内存反向、Philox 与独立 TMA/WGMMA

本批补齐 README 剩余的 H20 进阶路径：设备 dropout 随机数、FP16/BF16 与非连续布局的 Attention 前反向、独立教学版 TMA/WGMMA。B 系列实机验证继续跳过。

## 已验证范围

| 路径 | GPU 测试 | 独立参考与边界 |
| --- | ---: | --- |
| [Philox dropout](../../kernels/operators/dropout_philox/README.md) | 24 | Random123 已知答案、cuRAND 逐字对照、offset/分段/Graph/概率边界 |
| [低内存 Attention](../../kernels/attention/fused_training/README.md) | 45 | FP64 autograd，FP32/FP16/BF16、三种布局、GQA、causal、dropout、空输入 |
| [独立 TMA/WGMMA](../../kernels/gemm/hopper/README.md) | 12 | FP64 GEMM，坐标片段、多 CTA、多 K 阶段、tensor map 复用、Graph |
| [Triton Softmax 修复](../../kernels/operators/triton_softmax/README.md) | 35 | 新增物理偏移超过 `2^31` 的用例，修复 int32 stride 乘法溢出 |

全量回归 **393 passed**（十组实验，4.18 秒），见 [all-pytest.txt](checks/all-pytest.txt)。以上四组均通过 memcheck、racecheck、synccheck：零错误、零 race hazard。三种精度、三种布局等是参数组合测试，不代表覆盖所有可能 stride 或数值条件。完整原始输出在 [checks](checks/)，失败复现与修复后的检查分开保存。

## Attention：用重算换辅助存储

![H20 实测：低内存 Attention 的时间与存储取舍](figures/attention-memory.svg)

FP32，B=1、Hq=4、Hkv=2、D=Dv=32、右下对齐 causal。保存 P/dS 的上一版与本版都计算 forward+backward；dropout 使用相同逻辑 mask。时间单位为微秒，辅助存储不含输入、正常输出和最终梯度。

| Lq/Lk，dropout | 上一版时间 | 重算版时间 | 上一版辅助存储 | 本版辅助存储 |
| --- | ---: | ---: | ---: | ---: |
| 33/35，p=0 | 26.546 | 111.067 | 36.094 KiB | 1.547 KiB |
| 128/128，p=0.2 | 120.890 | 479.493 | 576 KiB | 6 KiB |

128×128 样例辅助存储减少 **96 倍**，时间约为上一版的 **3.97 倍**。本版用两次反向 kernel 启动重算概率并 gather GQA 梯度，避免 P/dS/mask 的二次方存储；逐键 CTA 归约和重复读取的代价很大，不能将省存储解释为更高吞吐。

另测 FP16 BSHD 转置、BF16 feature 切片及连续 BF16，五组输入的常规输出最大绝对误差不超过 `5.31e-7`，梯度不超过 `4.59e-6`，参考来自同一量化输入的 FP64 autograd。输出和梯度为 FP32。BF16 128×128 前向为 85.251 us，PyTorch SDPA 前向为 7.801 us；后者输出为 BF16，不与本版反向时间混比。

`prepare` 的辅助张量为 m/l/delta，共 `12×B×Hq×Lq` 字节。128×128 用例的 CUDA allocator 实测增加 71680 字节，包含 65536 字节正常输出和 6144 字节辅助数组；其他尺寸受 allocator 对齐影响，原始记录分别列出逻辑存储量与实际分配量。

原始样本：[attention-fused.json](attention-fused.json)。FP64 校验、构建和分配均在计时外。大公共分数的相消误差边界另见实验说明，不能套用上述常规误差上界。

## TMA：搬运变快，整体仍有优化空间

![H20 实测：同步搬运与 TMA 的同一 WGMMA 计算](figures/hopper.svg)

连续 FP16 `A[M,K] @ B[N,K].T`，FP32 输出；所有版本输入一致、输出预分配。tensor map 在计时前编码。

| M/N/K | 同步搬运+WGMMA us | TMA+WGMMA us | PyTorch mm us |
| --- | ---: | ---: | ---: |
| 64/8/16 | 1.733 | 1.359 | 1.990 |
| 128/64/128 | 8.515 | 3.920 | 2.228 |
| 512/512/512 | 45.167 | 21.183 | 4.700 |
| 64/64/2048 | 122.031 | 44.913 | 4.783 |

TMA 版相对同步搬运约快 1.28–2.72 倍，但除最小输入外仍慢于库。该实现刻意保留单缓冲、64×8 小块与逐轮等待，验证 descriptor、mbarrier parity、代理可见性和完成顺序，没有实现成熟库的流水线与数据复用策略。

FP64 参考的最大绝对误差从 `8.87e-7` 到 `4.63e-4`；较长 K 的累加误差不能沿用小输入的绝对误差界。原始样本：[hopper.json](hopper.json)。

实际加载库使用 `compute_90a → sm_90a`，源码与二进制摘要、生成命令见 [inspection.json](instructions/inspection.json)。[PTX](instructions/hopper.ptx) 中 2 条 WGMMA MMA、4 条 TMA copy；实际库的 [SASS](instructions/hopper.sass.txt) 中 2 条 HGMMA、4 条 UTMALDG。这些是静态行数，不能当作运行时计数。[资源记录](instructions/resources.txt)显示同步版 32 registers、3328 shared bytes，TMA 版 30 registers、3336 shared bytes，无 local/stack spill。

## 修复一个真实 stride 越界

Softmax 只有 51 个逻辑元素，仍可能跨越超过 `2^31` 的物理元素偏移：`shape=(3,17)`、`stride=(2^30+256,1)`。原实现的行编号与 stride 在 int32 中先相乘，最终地址溢出。修复前 [memcheck](checks/triton-large-offset-before.txt)报出 invalid read 和 CUDA launch failure；该失败不是当前版本的验收结果。

修复在乘法前将行/列编号转换为 int64。新版本同一用例对照 FP64 Softmax，35 个测试和三种 Sanitizer 全通过，并重新测量原来的 12 组输入，见 [triton-softmax.json](triton-softmax.json)。该回归会预留约 4 GiB 显存，只访问三条短行，H20 环境可运行。

## 环境、版本与复现

- context `default`、namespace `aicloud`，节点 `gpulingjun010013003163.et117`，借卡 GPU 2：`GPU-d4dfec14-42a9-c995-53c7-2348fa6009b1`。创建前实测 4 MiB、0% 使用率且无计算进程；CUDA 仅看到这张卡。
- Model/MDS `debug-pengyu-kernels-fused-1023`，Pod `debug-pengyu-kernels-fused-1023-c12d-default-0`；对象 UID 与创建时间见 [ownership.json](ownership.json)。`0/1 Running` 为无业务流量的 sleep 调试模式。
- NVIDIA H20 SM90、78 SM，驱动 570.124.06、CUDA 13.0.48、Python 3.12.3、PyTorch 2.14.1+cu130、Triton 3.8.0、pytest 9.1.1；镜像摘要与实际软件/占用探测见 [environment.json](environment.json)。使用已有镜像，不宣称验证空白系统安装。
- 本批从 `13a530b` 接续，随机数先提交为 `c38635b`；后续实验以该提交为 base，实际测试源码由原始 benchmark 的 `source_sha256` 固定。不是只凭提交号推断尚未提交的源码内容。
- 计时：20 次预热、每张 Graph 32 次调用、每轮 10 次 replay、7 轮随机顺序；CUDA Events，报告每调用设备时间。不包含主机派发、传输、构建和准备，不作为冷缓存或端到端服务吞吐。

```bash
python3 tools/probe_gpu.py --output results/local/environment.json
python3 tools/check_gpu.py --suite all --output-dir results/local/checks
python3 -m kernels.attention.fused_training.benchmark --output results/local/attention-fused.json
python3 -m kernels.gemm.hopper.benchmark --output results/local/hopper.json
python3 -m kernels.gemm.hopper.inspect --output-dir results/local/instructions
python3 -m kernels.operators.triton_softmax.benchmark --output results/local/triton-softmax.json
python3 tools/plot_completion_results.py --results-dir results/local
```

四组检查分别使用 `--suite dropout/attention-fused/hopper/triton-softmax`；每组依次附加 `--sanitizer memcheck/racecheck/synccheck`。绘图需 Matplotlib，脚本及原始 JSON 摘要见 [provenance.json](figures/provenance.json)。更早的 311 个测试与上游案例证据保留在[第二批报告](../h20-2026-10-23/README.md)，本批没有重新构建全部上游。

## 收尾检查与清理

本批功能分四次提交：`c38635b`（Philox）、`5671b74`（低内存 Attention）、`b3ed48e`（独立 Hopper）、`022b539`（Triton 大 stride 修复），报告与导航另作一批。全部新基准内的源码摘要已与最终文件逐项核对；汇总见 [validation-sources.json](validation-sources.json)。本地 `python3 tools/check_all.py` 的十项检查通过，新建/修改的 Python 实现及工具通过 Ruff 检查与格式检查。

结束探测 [environment-after.json](environment-after.json)显示所用 GPU 为 4 MiB、0% 利用率且无计算进程。删除前分别核对本次 Model/MDS 的 UID，等待 Model/Pod 完成删除后再删除 MDS。2026-10-23 06:57:54 UTC 回查：Model 不存在、MDS 不存在、匹配 Pod 数为 0，见 [cleanup.json](cleanup.json)。没有删除参考 Pod 或其他任务资源。
