# SHARP-4B／FinQ LoRA-200k CPU/NPU Benchmark 与 Profiling 报告

**执行日期：** 2026-10-28  
**项目目录：** `/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu`  
**历史路径：** `/home/naie/work/slai/user-fenfenhzong/finance_npu` 与项目目录映射到同一工作区  
**真实仓库：** `ya9919/sharp-4b`  
**仓库 revision：** `b193be50a410cf63cf606a8e5c3281057cce9d09`  
**报告别名：** SHARP-4B／FinQ，LoRA-200k；`sharp-4b-lora-200k` 不是本轮仓库名，也没有作为独立模型计数。  
**AscendBridge adaptation：** `sharp_4b_lora_200k`  
**状态：** AscendBridge check 通过，`.status.json` 为 `completed`

## 结论

本轮真实加载了 `ya9919/sharp-4b` 的 LoRA-200k adapter 和专属 FP32 decision head，并在 CPU 与 Ascend NPU 上完成了构造输入功能测试、数值对照、10 次 warmup + 20 次正式 Benchmark，以及独立 L1 Profiling。适配检查、CPU smoke、双逻辑 Chip NPU smoke 均通过。

正式 Benchmark 的完整请求 E2E 平均延迟为 CPU `15391.672 ms`、NPU `1380.054 ms`，E2E 加速比 `11.1529×`；forward 平均延迟为 CPU `15389.858 ms`、NPU `1377.825 ms`，forward 加速比 `11.1697×`。NPU 结果是 `npu:0,npu:1` 两个逻辑设备上的混合推理，部分文本层 CPU offload，visual 模块 CPU/meta offload，不能称为单卡纯 NPU。

## 1. 模型身份、权重和官方协议

- 目标包：`ya9919/sharp-4b`，revision `b193be50a410cf63cf606a8e5c3281057cce9d09`。
- 模型卡实际身份：`Qwen3.5-4B-Base + LoRA + decision head`，下游训练行数为 200,000；没有使用不存在的 `sharp-4b-lora-200k` 仓库。
- 底座：本地只读复用 `Qwen/Qwen3.5-4B-Base`，revision `1001bb4d826a52d1f399e183466143f4da7b741b`，路径为 `models/sharp-4b/qwen3.5-4b-base`，实际指向既有 base checkpoint；没有重新下载或修改共享原始权重。
- LoRA adapter：304 个 tensor，14,376,960 参数，源张量全部 finite，FP32；PEFT 版本 `0.21.2`，active adapter 为 `default`，未 merge。
- decision head：bias-free `(1, 2560)` FP32 Linear，2,560 参数，全部 finite。
- adapter 和 head 均与此前 LoRA-50k 字节不同；配置架构相同。对照及 SHA-256 见 [`model_manifest.json`](model_manifest.json)。
- 推理协议：BF16 backbone、最后一个非 padding token、FP32 L2 归一化特征、FP32 decision head、SDPA、`max_length=2048`、无 chat template、无静默截断、完整 state/question/全部候选/当前候选提示；`eval()`、`inference_mode()`、`use_cache=False`、Eager、`compile=False`、MHA Fast Path 关闭。
- 固定请求为复用的 4B `example_request.json`，SHA-256 为 `453ab3915f93a0624509ed71d36ac3467bcaede971e214ecba7f037d5aaa1258`，2 个候选，最大 token 长度169。

加载与 adapter 证据见 [`loading_validation.json`](loading_validation.json)、[`model_manifest.json`](model_manifest.json)、[`../adapter_diagnostic_cpu.json`](../adapter_diagnostic_cpu.json)、[`../adapter_diagnostic_npu.json`](../adapter_diagnostic_npu.json)。CPU/NPU 均观察到304个 LoRA hook 调用；禁用 adapter 时最大 logit 变化分别为 CPU `1.937143`、NPU `1.916135`，恢复启用后与启用状态一致。

## 2. 环境和实际拓扑

环境、导入路径和版本见 [`environment.json`](environment.json)。本轮使用已有 `.venvs/sharp-laya-npu` 和模型目录 vendor，没有执行 `uv sync`，没有量化、删层、截断请求或修改原始权重。

实际 NPU 显示为8个逻辑 NPU、16个物理 Chip，`Health=OK`。测试期间每个逻辑设备约使用 `59850–60130 MiB / 65536 MiB`，背景 HBM 持续高占用。磁盘 `/model` 约有581 TiB可用。快照见 [`../resource_snapshots/`](../resource_snapshots/)，汇总见 [`resource_summary.json`](resource_summary.json)。没有终止其他用户或系统进程；测试结束没有本轮 NPU 进程残留。

显式 device map 和运行时设备证据见 [`topology.json`](topology.json)：

- `npu:0`：embedding、layers 0–11、`lm_head`；
- `npu:1`：layers 16–27、text norm、decision head；
- CPU offload：layers 12–15、28–31；
- visual：CPU/offload 与 meta 占位，文本请求不使用 visual；
- 运行时参数设备集合为 `meta,npu:0,npu:1`，head 在 `npu:1`。

单 Chip 没有重复尝试。背景 HBM 约只剩5 GiB级余量，既有 head-only 4B 单 Chip 测试已有约8.46 GiB申请证据，LoRA还需额外 adapter 内存；继续尝试会重复已知容量风险。

首次 NPU Benchmark 因根 overlay 已满、CANN 无法写 `/home/naie/Ascend/latest/.lock` 而在 warmup 前失败，错误为 `No space left on device`，没有产生有效计时。随后仅清理陈旧 CANN plog（超过1小时，释放约3.12GB），保留本轮 `/model` 产物并重跑成功。失败日志仍保存在 [`npu_run.log`](npu_run.log) 中，正式结果仅采用重试文件。

## 3. 功能、数值和稳定性

公开 `qa_examples.json` 缺少原始 household state，因此不能把公开 reference answer 迁移到构造 state，也不具备真实带标签 ConsumptionQA 准确率条件。本轮使用四个明确标注为构造输入的 state；`reference_choice` 保持 `null`。

- CPU/NPU choice 一致率：4/4（100%）。
- 所有输出 finite，概率和均在 `1±1e-5`。
- 最大绝对 logit 差：`0.0243756771`。
- 最大绝对 probability 差：`0.0059429407`。
- 四题 token 长度完全一致。
- CPU 与 NPU 正式20次均无错误；CPU/NPU 正式请求的 choices 集合均为 `{2}`，每个设备在固定请求的重复输出 choice 稳定。
- 数值判定规则已写入 [`correctness.json`](correctness.json)：不套用此前模型的观测误差阈值，分别检查 finite、概率和、token长度、choice和最大绝对误差。

原始四题结果、逐题 logits/probabilities 和比较见 [`../functional_cpu.json`](../functional_cpu.json)、[`../functional_npu.json`](../functional_npu.json)、[`correctness.json`](correctness.json)。

## 4. CPU/NPU Benchmark

CPU/NPU 是两个独立进程，各自只加载一个 predictor；模型加载与推理分开。CPU 为4个 intra-op、4个 inter-op 线程。NPU 每次计时前后同步 `npu:0` 和 `npu:1`，并等待最终结构化结果回到 CPU。一个 request 包含该题全部2个候选。preprocess 包含 tokenize/padding；forward 包含候选 backbone、LoRA、pooling、head；postprocess 包含 softmax、choice 和结果回传；E2E 包含完整请求。

本轮按提示词的“至少20次”要求执行 **10 warmup + 20 formal**。CPU probe显示冷启动差异较大；正式结果使用独立进程、10次warmup后的20次稳态记录。此前七个版本多采用100 formal，因此跨报告比较必须注明这一差异。

| 设备/阶段 | Loading (ms) | Mean (ms) | Std (ms) | P50 (ms) | P95 (ms) | Min–Max (ms) | Throughput (req/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU preprocess | 7266.170 | 1.628 | 0.163 | 1.633 | 1.876 | 1.406–1.956 | 614.220 |
| CPU forward | — | 15389.858 | 536.743 | 15537.847 | 16001.875 | 14086.336–16029.172 | 0.064978 |
| CPU postprocess | — | 0.175 | 0.019 | 0.171 | 0.204 | 0.149–0.219 | 5728.412 |
| **CPU E2E** | — | **15391.672** | **536.728** | **15539.588** | **16003.708** | **14088.004–16030.815** | **0.064970** |
| NPU preprocess | 7629.982 | 1.604 | 0.202 | 1.562 | 1.944 | 1.318–2.019 | 623.601 |
| NPU forward | — | 1377.825 | 21.444 | 1379.827 | 1404.437 | 1329.897–1405.187 | 0.725782 |
| NPU postprocess | — | 0.617 | 0.055 | 0.605 | 0.705 | 0.544–0.763 | 1620.011 |
| **NPU E2E** | — | **1380.054** | **21.426** | **1382.157** | **1407.085** | **1332.187–1407.257** | **0.724609** |

原始逐次记录见 [`cpu.json`](cpu.json) 和 [`npu.json`](npu.json)，汇总见 [`summary.json`](summary.json)。

加速比定义为 CPU 平均延迟 / NPU 平均延迟：

- forward：`15389.858 / 1377.825 = 11.1697×`；
- E2E：`15391.672 / 1380.054 = 11.1529×`；
- NPU/CPU完整请求吞吐比：`11.1530×`。

模型加载时间没有并入稳态加速比：本轮 CPU `7266.170 ms`、NPU `7629.982 ms`，且NPU为混合多设备拓扑。

CPU 原生 Fast Path 补充结果本轮没有单独执行；主基线按要求保持 MHA Fast Path 关闭，报告不把缺失的 Fast Path 结果写成数据。

## 5. 独立 Profiling 与瓶颈

Profiling 使用独立进程，LoRA保持启用，L1、CPU+NPU activities、`record_shapes=True`、`profile_memory=False`，预热3个完整请求后采集1个请求；计时不混入正式 Benchmark。原始目录为 [`profiling/`](profiling/)，元数据为 [`profiling_metadata.json`](profiling_metadata.json)，自定义 CSV/Kernel/API 解析为 [`profiling_analysis_custom.json`](profiling_analysis_custom.json)，trace解析为 [`trace_analysis.json`](trace_analysis.json)。

实测证据：

- Profile wall-clock request：`1448.338 ms`。
- step trace 两设备累计 compute：`1021.447 ms`；累计 Stage：`2135.811 ms`；这些是设备侧/多设备统计，包含并行与准备阶段，不能直接相加当作 wall-clock。
- `MatrixTriangularSolve`：48次、设备累计 `945.031 ms`，约占累计 compute `92.5%`；设备0为30次/593.578 ms，设备1为18次/351.453 ms。
- 主要 kernel：`aclnnTriangularSolve_TriangularSolveAiCPU_MatrixTriangularSolve`，shape为同一类 triangular solve；名称里的 `AiCPU` 不能单独证明模型计算发生 CPU fallback。
- 其后是 `MatMulV2` 553次/18.078 ms、`Mul` 893次/10.486 ms、`TransData` 96次/5.804 ms、`Transpose` 312次/5.648 ms、`Cast` 819次/4.354 ms、`Add` 683次/4.293 ms。LoRA hook已证明 adapter参与，但仅凭同名 MatMul不能把每个开销精确拆成 LoRA/底座。
- API侧：`aclrtSynchronizeStream` 763.748 ms/187次，`aclrtMemcpy` 257.590 ms/190次，`aclrtSetDevice` 122.361 ms/5768次，kernel launch合计约86.532 ms。API时间存在嵌套和跨设备归因，不能与operator时间直接相加。
- trace共335,571事件，NPU op类型131、CPU op类型79；`fallback_ops=[]`、`suspected_fallback_ops=[]`、`fallback_confidence=none`，当前采样没有确认的算子fallback。H2D/D2H事件计数为0只表示本次采集未捕获对应事件，不能证明不存在所有隐式搬运。
- trace中的 CPU dispatch 类型包括 `conv1d`、`linear`、`scaled_dot_product_attention`，以及 `to/copy/transpose` 等轻量调度；它们不能单独等同于fallback。显式的CPU文本层是规划内的offload。运行日志还记录 `causal_conv1d` 和 `flash-linear-attention` 未安装而使用参考 PyTorch 实现；本轮只定位瓶颈，没有安装或替换算子。

## 6. 与此前版本比较

此前 4B head-only 和 LoRA-50k 使用相同的Qwen3.5-4B-Base家族、2候选、BF16 backbone + FP32 head、Eager/fast off/compile off和相近输入；但本轮正式样本数为20而此前多为100，且本轮LoRA混合拓扑显式CPU offload文本层，因此只作实测参考，不能把差异归因于训练行数或单一LoRA开销。

| 版本 | 架构/方法 | CPU E2E mean (ms) | NPU E2E mean (ms) | NPU拓扑 | 统计口径/标签 |
|---|---|---:|---:|---|---|
| SHARP-322M | Laya原生，FP32 | 7643.02 | 23.19 | 单 `npu:0`，参数全NPU | 10/100；公开state缺失，无本机标签 |
| SHARP-322M-MLX | MLX转换PyTorch checkpoint | 以适配报告为准，未与4B严格合并 | 以适配报告为准 | 单 `npu:0` | MLX适配报告/固定样例，配置不同 |
| SHARP-421M | Laya原生，FP32 | 9363.25 | 29.27 | 单 `npu:0` | 10/100；公开state缺失 |
| SHARP-421M-MLX | MLX转换checkpoint，FP32 | 固定样例 CPU 2981.19 | 固定样例 NPU 372.43 | 单 `npu:0` | 适配报告为单样例/不同输入统计 |
| SHARP-4B-head-50k | head-only | 15106.812 | 1012.216 | 双逻辑Chip，visual CPU/meta | 10/100；公开state缺失 |
| SHARP-4B-head-200k | head-only | 14966.016 | 1014.580 | 双逻辑Chip，visual CPU/meta | 10/100；公开state缺失 |
| SHARP-4B-lora-50k | LoRA + head | 14932.271 | 1609.511 | 双逻辑Chip，部分文本层CPU | 10/100；公开state缺失 |
| **本轮 SHARP-4B／FinQ LoRA-200k** | **LoRA + head** | **15391.672** | **1380.054** | **双逻辑Chip，部分文本层CPU，visual CPU/meta** | **10/20；公开state缺失** |

本轮相对 LoRA-50k 的 E2E NPU 均值为 `1380.054 / 1609.511 = 0.8574`，约低14.26%；CPU E2E为 `15391.672 / 14932.271 = 1.0308`，约高3.08%。这两个数字仅是不同运行轮次、不同adapter、不同资源时刻的参考，且两轮均为混合拓扑；不能解释为200k训练数据直接改变推理计算量。head-only与LoRA的差异还包含文本层CPU offload差异。

官方模型卡的 74.1435% accuracy、36.7343% question-macro F1 仅作外部参考；本机没有完整 household state/label，不作为本机准确率。

## 7. 可复现命令

以下命令从项目目录执行；vendor、CANN路径和可见设备显式写出，未使用无效的目录执行行：

```bash
cd /home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu
export ASCEND_RT_VISIBLE_DEVICES=0,1
export PYTHONPATH="$PWD/models/sharp-4b/vendor:$PWD/models/sharp-4b/adaptation:/home/naie/jpt_python/lib/python3.12/site-packages:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4

# AscendBridge dry-run / NPU smoke
/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu/.venvs/sharp-laya-npu/bin/python \
  /home/naie/.local/share/ascendbridge/repo/adaptations/sharp_4b_lora_200k/demo.py --dry-run
/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu/.venvs/sharp-laya-npu/bin/python \
  /home/naie/.local/share/ascendbridge/repo/adaptations/sharp_4b_lora_200k/demo.py --smoke-test --device npu:0,npu:1

# Correctness
$PWD/.venvs/sharp-laya-npu/bin/python models/sharp-4b/adaptation/functional_test.py \
  --device cpu --input models/sharp-4b/adaptation/functional_requests.json \
  --output models/sharp-4b/adaptation/functional_cpu.json
$PWD/.venvs/sharp-laya-npu/bin/python models/sharp-4b/adaptation/functional_test.py \
  --device npu:0,npu:1 --input models/sharp-4b/adaptation/functional_requests.json \
  --output models/sharp-4b/adaptation/functional_npu.json

# Benchmark（正式口径：10 warmup + 20 formal）
$PWD/.venvs/sharp-laya-npu/bin/python models/sharp-4b/adaptation/benchmark/benchmark.py \
  --device cpu --warmup 10 --iterations 20 \
  --output models/sharp-4b/adaptation/benchmark/cpu.json
$PWD/.venvs/sharp-laya-npu/bin/python models/sharp-4b/adaptation/benchmark/benchmark.py \
  --device npu:0,npu:1 --warmup 10 --iterations 20 \
  --output models/sharp-4b/adaptation/benchmark/npu.json

# 独立 L1 Profiling
$PWD/.venvs/sharp-laya-npu/bin/python models/sharp-4b/adaptation/benchmark/profile_npu.py

# AscendBridge 完整检查
cd /home/naie/.local/share/ascendbridge/repo
/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu/.venvs/sharp-laya-npu/bin/python \
  adaptation/scripts/check_adaptation.py --adapt sharp_4b_lora_200k
```

## 8. 交付索引和未完成项

- 模型身份、revision、SHA-256、adapter/head核验：[`model_manifest.json`](model_manifest.json)、[`loading_validation.json`](loading_validation.json)。
- 拓扑和实际设备：[`topology.json`](topology.json)。
- AscendBridge：`../../../../../../.local/share/ascendbridge/repo/adaptations/sharp_4b_lora_200k/`，以及 [`check_adaptation.log`](../check_adaptation.log)、[`dry_run.log`](../dry_run.log)、[`smoke_npu_bridge.log`](../smoke_npu_bridge.log)。
- 正确性与稳定性：[`../functional_cpu.json`](../functional_cpu.json)、[`../functional_npu.json`](../functional_npu.json)、[`correctness.json`](correctness.json)。
- Benchmark：[`benchmark.py`](benchmark.py)、[`cpu.json`](cpu.json)、[`npu.json`](npu.json)、[`summary.json`](summary.json)。
- Profiling：[`profile_npu.py`](profile_npu.py)、[`profiling/`](profiling/)、[`profiling_metadata.json`](profiling_metadata.json)、[`profiling_analysis_custom.json`](profiling_analysis_custom.json)、[`trace_analysis.json`](trace_analysis.json)。

尚未完成的项目是：

1. 完整 ConsumptionQA 带标签准确率评测：公开包缺少原始 household state 和独立标签，无法合法构造真实准确率；
2. 纯单 Chip NPU 基线：当前持续高 HBM 和已有容量证据不允许安全建立，不能用双逻辑Chip混合结果替代；
3. CPU Fast Path 补充测量：本轮主任务只要求 fast path 关闭，未额外执行该非主基线；
4. 性能优化：本轮仅定位瓶颈，未进行 MatrixTriangularSolve 替换、LoRA merge 或其他优化。

上述限制不影响本轮“真实加载目标仓库、AscendBridge NPU参与推理、功能/数值/Benchmark/独立Profiling通过”的部署结论，但限制了跨模型严格性能归因和完整业务准确率结论。
