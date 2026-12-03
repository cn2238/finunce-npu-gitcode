# SHARP-4B LoRA-50k AscendBridge 部署、正确性、Benchmark 与 Profiling 报告

**执行日期：** 2026-10-28  
**项目目录：** `/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu`  
**历史路径映射：** `/home/naie/work/slai/user-fenfenhzong/finance_npu` 与项目目录解析到同一工作区 inode。  
**模型：** `ya9919/sharp-4b-lora-50k`  
**模型 revision：** `6bfb141158ec46103a36ec1392ece592d571e157`  
**适配目录：** `/home/naie/.local/share/ascendbridge/repo/adaptations/sharp_4b_lora_50k`  

## 结论

本轮 `sharp_4b_lora_50k` 已完成独立 AscendBridge adaptation、CPU/NPU smoke、四题构造输入功能验证、CPU/NPU 正确性对照、10 次 warmup + 100 次正式 Benchmark 和独立 L1 Profiling。`.status.json` 为 `completed`，`check_adaptation.py --adapt sharp_4b_lora_50k` 实际通过。

模型确实加载并启用了本轮未合并 LoRA adapter 与专属 FP32 decision head。CPU 和 NPU 的 adapter 启用/禁用诊断分别显示最大 logit 差约 1.9822/1.9812，且 304 个 LoRA 张量的 hook 在 forward 中被调用；恢复启用后 logits 与启用前一致。LoRA 参数数量为 14,376,960，源张量全部 finite，加载后 adapter dtype 为 FP32。官方 LoRA 协议保留为 BF16 backbone、FP32 最后非 padding hidden state 的 L2 归一化、FP32 decision head；没有采用 head-only 的 BF16 feature round-trip。

受每个 Chip 持续高 HBM 占用限制，本轮实际 NPU 拓扑是两个逻辑设备 `npu:0,npu:1`，显式分布文本层，部分文本层 CPU offload，visual 模块 CPU/meta offload。它不是纯单卡 NPU 结果，也不把两个 Chip 称作两张物理卡。单 Chip 没有重复尝试：已有 head-only 单 Chip 约需 8.46 GiB，而当前每 Chip 可用空间约 5 GiB，LoRA 还会增加 adapter 参数；继续尝试会产生已知 OOM 风险。

## 模型与加载核验

| 项目 | 实际值 |
|---|---|
| method | `lora` |
| base model | `Qwen/Qwen3.5-4B-Base` |
| base revision | `1001bb4d826a52d1f399e183466143f4da7b741b` |
| LoRA PEFT | `r=16`, `lora_alpha=32`, `dropout=0`, `inference_mode=true` |
| target modules | `q_proj,out_proj,o_proj,in_proj_qkv,in_proj_z,in_proj_a,v_proj,k_proj,in_proj_b` |
| adapter tensors | 304 个，14,376,960 参数，全部 finite |
| adapter dtype | FP32（官方 PEFT 默认 dtype 行为） |
| decision head | `(1,2560)`，FP32，bias-free，finite |
| prompt | full state/question/all options/focus，`max_length=2048`，无 chat template、无静默截断 |
| attention | SDPA；MHA Fast Path 关闭 |
| mode | Eager，`compile=False`，`eval()`，`inference_mode()`，`use_cache=False` |

全部来源、revision、SHA-256、head metadata、adapter tensor shape/dtype 和运行时包路径见 [`model_manifest.json`](./model_manifest.json)。固定请求 `example_request.json` SHA-256 为 `453ab3915f93a0624509ed71d36ac3467bcaede971e214ecba7f037d5aaa1258`，候选数为 2，最大 token 长度为 169。

## 环境与资源

实际运行环境记录在 [`environment.json`](./environment.json)：Python 3.12.13、aarch64、PyTorch 2.12.0+cpu、torch_npu 2.12.0、CANN 9.1.0、Transformers vendor 5.21.0、Accelerate 1.15.0、PEFT 0.21.2、safetensors 0.8.0。PEFT 与 Transformers 使用本轮模型目录下的 vendor；未执行 `uv sync`，未重新下载底座，未修改原始权重。

运行前后 `npu-smi`、进程和磁盘快照保存在 [`resource_snapshots/`](../resource_snapshots/)。8 个逻辑 NPU、16 个物理 Chip 均为 `Health=OK`；HBM 约为 59848–60226 MiB / 65536 MiB，持续高占用；Benchmark 和 Profiling 结束后无本轮运行中的 NPU 进程。磁盘约 582 TiB 可用，Profiling 目录约 192 MiB。没有终止其他用户或系统进程。

## 功能与正确性

使用四个公开 QA 主题对应的明确构造 state 执行独立 CPU/NPU 进程；公开 `qa_examples.json` 缺少原始 household state，因此 `reference_choice` 保持 `null`，以下是构造输入功能测试，不是官方 ConsumptionQA 准确率。

- CPU/NPU choice 一致率：4/4。
- CPU/NPU 输出全部 finite，概率和均在 `1±1e-5`。
- 最大绝对 logit 差：`0.0113368034`。
- 最大绝对 probability 差：`0.0018555522`。
- 四个样本 token 长度均一致。
- 4 个请求的 CPU 和 NPU 输出、设备/dtype、阶段耗时见 [`functional_cpu.json`](../functional_cpu.json)、[`functional_npu.json`](../functional_npu.json) 和 [`correctness.json`](./correctness.json)。

正式 Benchmark 的 100 次 CPU/NPU 输出也逐次检查 finite；CPU choice 集合为 `{2}`，NPU choice 集合为 `{2}`。

## CPU/NPU Benchmark

计时边界按完整请求（两个候选一起评分）定义。每轮独立加载一个预测器；CPU 使用 4 个 intra-op 和 4 个 inter-op 线程；NPU 使用 `ASCEND_RT_VISIBLE_DEVICES=0,1`，计时前后同步 `npu:0` 与 `npu:1`。preprocess 包括 tokenize/padding，forward 包括候选 backbone + LoRA + pooling + head，postprocess 包括 logits 回 CPU、softmax 和 choice；加载时间单列。Profiling 没有混入 Benchmark。

| 指标 | CPU | NPU 双逻辑 Chip |
|---|---:|---:|
| Model loading | 7,937.877 ms | 7,333.346 ms |
| Warmup | 10 | 10 |
| Formal requests | 100 | 100 |
| Forward mean | 14,930.446 ms | 1,607.465 ms |
| Forward std | 853.663 ms | 29.585 ms |
| Forward P50 / P95 | 15,014.789 / 16,019.406 ms | 1,602.653 / 1,664.371 ms |
| E2E mean | 14,932.271 ms | 1,609.511 ms |
| E2E std | 853.655 ms | 29.586 ms |
| E2E P50 / P95 | 15,016.411 / 16,021.231 ms | 1,604.557 / 1,666.190 ms |
| E2E min / max | 12,285.529 / 16,088.938 ms | 1,522.646 / 1,708.372 ms |
| Throughput | 0.066969 req/s | 0.621307 req/s |

CPU/NPU 原始逐次记录分别在 [`cpu.json`](./cpu.json) 和 [`npu.json`](./npu.json)，汇总在 [`summary.json`](./summary.json)。

加速比按相同输入、相同请求定义计算：

- Forward mean speedup = `14930.446 / 1607.465 = 9.2882×`。
- E2E mean speedup = `14932.271 / 1609.511 = 9.2775×`。

LoRA 的 NPU E2E 均值相较此前 head-only 约 1.01 s 基线更高，且本轮增加了 CPU offload；该差异只作为实测配置差异记录，不把它归因于单一算子或训练样本数。

## 独立 Profiling 与瓶颈

Profiling 在独立进程完成，使用 torch_npu L1、CPU+NPU activities、`record_shapes=True`、`profile_memory=False`，预热 3 个完整请求后采集 1 个完整请求。原始目录为 [`profiling/`](./profiling/)，元信息为 [`profiling_metadata.json`](./profiling_metadata.json)，trace 解析为 [`trace_analysis.json`](./trace_analysis.json)，CSV/算子聚合为 [`profiling_analysis_custom.json`](./profiling_analysis_custom.json)。

实测证据：

- Profile wall-clock request：`1624.180 ms`。
- 两设备累计 compute（step CSV，不能当 wall-clock 直接相加）：`1019.516 ms`。
- `MatrixTriangularSolve`：48 次，累计算子设备时间 `942.379 ms`，约占累计 compute `92.4%`；设备 0 为 18 次/351.711 ms，设备 1 为 30 次/590.668 ms。
- 主要 kernel：`aclnnTriangularSolve_TriangularSolveAiCPU_MatrixTriangularSolve`。
- 主要 shape/实现信息来自 CANN profiler 的 operator/kernel CSV；名称中的 `AiCPU` 不能单独证明模型计算 CPU fallback。
- 其余热点包括 `MatMulV2` 553 次/18.176 ms、`Mul` 893 次/10.610 ms、`Cast` 819 次/4.328 ms、`Add` 683 次/4.509 ms；这些是包含 LoRA 路径在内的完整请求统计，单凭同名算子无法把每个 MatMul 归属于 LoRA 或底座。
- API 侧记录了 `aclrtSynchronizeStream` 722.171 ms、`aclrtMemcpy` 426.017 ms、`aclrtSetDevice` 151.785 ms；API 时间存在嵌套/跨设备归因，不能与 operator 时间直接相加。
- communication 为 0；trace 的 H2D/D2H 事件计数为 0。该采集覆盖不足以证明没有所有隐式搬运，只能说明未捕获到对应事件。
- trace 的 `fallback_ops` 和 `suspected_fallback_ops` 均为空。CPU dispatch 入口、AiCPU kernel 名称和 visual CPU/meta offload 单独都不构成文本计算 fallback 证据。

Profiling 的主要瓶颈仍是 `MatrixTriangularSolve`，其次是大量同步、搬运和 kernel launch 开销；LoRA 的额外投影已由 adapter hook 和启用/禁用诊断确认参与计算。本轮只定位瓶颈，没有进行算子替换、LoRA 合并或其他优化。

## 与此前 4B head-only 结果比较

| 版本 | 方法 | NPU 拓扑 | CPU E2E mean | NPU E2E mean | E2E speedup |
|---|---|---|---:|---:|---:|
| SHARP-4B head-50k | head-only | 双逻辑 Chip，visual CPU/meta | 15,106.812 ms | 1,012.216 ms | 约 14.93× |
| SHARP-4B head-200k | head-only | 双逻辑 Chip，visual CPU/meta | 14,966.016 ms | 1,014.580 ms | 14.7509× |
| 本轮 SHARP-4B LoRA-50k | LoRA + head | 双逻辑 Chip；选定文本层 CPU，visual CPU/meta | 14,932.271 ms | 1,609.511 ms | 9.2775× |

head-only 历史结果来自各自独立报告；本轮与它们输入、精度、Eager、fast path、候选数和 10/100 统计口径一致，但实际设备映射不同：LoRA 加载后为满足常驻 HBM 约束额外 CPU offload 了文本层。因此只能报告实测数值，不能把差异解释为纯 LoRA 计算开销，也不能把两个 Chip 当成单卡结果。模型卡中公开的 73.7289% 准确率和 36.6225% question-macro F1 是外部参考，不是本机准确率测量；本机没有完整带标签 state。

## 复现命令

以下命令均在项目目录执行，使用本轮已存在的 `.venvs/sharp-laya-npu` 和 vendor：

```bash
cd /home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu
export PYTHONPATH="$PWD/models/sharp-4b-lora-50k/vendor:$PWD/models/sharp-4b-lora-50k/adaptation:$PYTHONPATH:/home/naie/jpt_python/lib/python3.12/site-packages"
export ASCEND_RT_VISIBLE_DEVICES=0,1
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

# AscendBridge dry-run / smoke
/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu/.venvs/sharp-laya-npu/bin/python \
  /home/naie/.local/share/ascendbridge/repo/adaptations/sharp_4b_lora_50k/demo.py \
  --dry-run
/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu/.venvs/sharp-laya-npu/bin/python \
  /home/naie/.local/share/ascendbridge/repo/adaptations/sharp_4b_lora_50k/demo.py \
  --smoke-test --device npu:0,npu:1

# Correctness
$PWD/.venvs/sharp-laya-npu/bin/python models/sharp-4b-lora-50k/adaptation/functional_test.py \
  --device cpu --input models/sharp-4b-lora-50k/adaptation/functional_requests.json \
  --output models/sharp-4b-lora-50k/adaptation/functional_cpu.json
$PWD/.venvs/sharp-laya-npu/bin/python models/sharp-4b-lora-50k/adaptation/functional_test.py \
  --device npu:0,npu:1 --input models/sharp-4b-lora-50k/adaptation/functional_requests.json \
  --output models/sharp-4b-lora-50k/adaptation/functional_npu.json

# Benchmark
$PWD/.venvs/sharp-laya-npu/bin/python models/sharp-4b-lora-50k/adaptation/benchmark/benchmark.py \
  --device cpu --warmup 10 --iterations 100 --output models/sharp-4b-lora-50k/adaptation/benchmark/cpu.json
$PWD/.venvs/sharp-laya-npu/bin/python models/sharp-4b-lora-50k/adaptation/benchmark/benchmark.py \
  --device npu:0,npu:1 --warmup 10 --iterations 100 --output models/sharp-4b-lora-50k/adaptation/benchmark/npu.json

# Independent L1 profiling
$PWD/.venvs/sharp-laya-npu/bin/python models/sharp-4b-lora-50k/adaptation/benchmark/profile_npu.py

# Adaptation gate
cd /home/naie/.local/share/ascendbridge/repo
$PWD/../..  # adaptation check is run from the framework repository root
/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu/.venvs/sharp-laya-npu/bin/python \
  adaptation/scripts/check_adaptation.py --adapt sharp_4b_lora_50k
```

## 交付索引与未完成事项

- 适配与 smoke：`adaptation/qwen_decision.py`、`run_smoke.py`、`smoke_result.json`、`smoke_npu_bridge.log`、`ascendbridge_status.json`。
- 模型身份/加载：`benchmark/model_manifest.json`、`build_manifest.py`、`adapter_diagnostic_cpu.json`、`adapter_diagnostic_npu.json`。
- 正确性：`functional_requests.json`、`functional_cpu.json`、`functional_npu.json`、`benchmark/correctness.json`、`compare_functional.py`。
- Benchmark：`benchmark/benchmark.py`、`cpu.json`、`npu.json`、逐次日志和资源快照。
- Profiling：`benchmark/profile_npu.py`、`profiling/`、`profiling_metadata.json`、`profiling_analysis_custom.json`、`trace_analysis.json`。

未完成项目是完整 ConsumptionQA 带标签准确率评测和纯单 Chip 基线：前者需要原始 household state/label，本地公开包未提供；后者在当前持续高 HBM 占用下不具备容量条件，避免重复已知 OOM。没有据此更新官方准确率，也没有把双 Chip + CPU/meta offload 结果描述为单卡 NPU。
