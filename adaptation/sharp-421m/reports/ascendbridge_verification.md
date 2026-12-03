# SHARP-421M AscendBridge 复盘与昇腾 NPU 验证报告

- 验证日期：2026-10-26 UTC
- 项目根目录：`/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu`
- 模型目录：`models/sharp-421m`
- 新增验证产物：`verification/20261026/`
- 验证范围：本地 Python Eager 单样例；不包含 HTTP 服务、批量精度集或性能优化

## 1. 执行摘要

SHARP-421M 的完整本地权重存在，且本次通过 Laya 的真实加载路径完成了 CPU 和 Ascend NPU 单样例前向推理。CPU 复现退出码为 0、耗时 31.063 s；NPU 复现退出码为 0、耗时 17.756 s，使用 `npu:0` 和显式关闭 Transformer MHA Fast Path 的 Slow Path。

当前 CPU 输出与历史 `sharp_cpu_result.json` 完全一致；当前 NPU 输出与历史 `sharp_npu_result.json` 和 `sharp_npu_slowpath_result.json` 均完全一致。CPU 与 NPU 的离散选择均为 `3`，三个概率的最大绝对差为 `0.0001`，没有 NaN/Inf。由于输出 JSON 只保留 4 位小数且只验证一个请求，本报告把“该样例通过”与“完整精度验证”分开，整体结果验证级别记为 `PARTIAL`。

现有 Profiling 是有效的真实 NPU 运行数据：原始目录含 `kernel_details.csv`、`task_time.csv`、`step_trace_time.csv`、`trace_view.json` 和 SQLite 数据库；记录 1,667 条 Kernel、59 个 Kernel 名称、1 个 Step，Step 时序为 34.6595 ms，其中 Computing 为 15.19682 ms。AscendBridge Trace 检查未发现已确认的 fallback：`fallback_confidence=none`、`has_fallback=false`，但该结论只覆盖这一次采样和这些 shape。

AscendBridge v2.5 的 `benchmark_tool.py profiling` 和 `trace` 已实际执行。标准 `adaptation/scripts/verify_environment.py` 不适用于本项目，因为它要求标准 `adaptations/<name>/`、`pyproject.toml`、`demo.py` 并会重建隔离环境；调用它会违反本阶段禁止重建/重装环境的约束，因此标记为 `NOT APPLICABLE`。当前状态达到可复现的本地 NPU 推理，但没有达到 HTTP API 工程化服务部署。

## 2. 环境信息

| 项目 | 实际值 | 证据 |
|---|---|---|
| Python | 3.12.13 | `verification/20261026/env_check.txt` |
| Python 可执行文件 | `.venvs/sharp-laya-npu/bin/python` | 同上 |
| PyTorch | 2.12.0+cpu | 同上 |
| torch_npu | 2.12.0 | 同上、Profiler metadata |
| Transformers | 4.57.6 | 同上 |
| Laya | 0.4.2 | 同上；`src/laya` Git tag `v0.4.2` |
| Laya Git commit | `68804629e8ccd9d616d48a40e87de9fabbeae069` | `models/sharp-421m/requirements.txt`、`git -C src/laya` |
| CANN | 9.1.0，`V100R001C11SPC001B243` | `/usr/local/Ascend/cann-9.1.0/aarch64-linux/ascend_toolkit_install.info`、Profiler metadata |
| npu-smi | 25.5.2 | `npu-smi info` |
| NPU | `Ascend910_9382`，约 62,740 MB/设备 | `torch.npu.get_device_properties(0)` |
| 可见设备 | 16 | `torch.npu.device_count()` |
| torch_npu 初始化 | `is_available=True`，当前设备 0 | `verification/20261026/env_check.txt` |

运行时出现 CANN 目录 owner warning，以及一次 allocator 的 32-byte padding warning；两者没有阻止本次推理。`npu-smi` 显示设备健康为 OK；设备上存在其他进程占用其他 NPU 资源，这是运行环境状态，不是本模型加载失败证据。

## 3. 模型和依赖信息

`models/sharp-421m/` 包含：

- `model.safetensors`：842,609,220 bytes，SHA-256 `5b8cda43c63beaccf014e12845f6205d74e78695abfe60839ef41491b2fdebe9`。
- Safetensors 可读，206 个权重键，权重张量元素总数 421,293,830；本次 Laya `load_state_dict(..., strict=True)` 加载成功。
- `rl_agent_config.json`：合法 JSON，指定 `answerdotai/ModernBERT-large`、2 层 head、`max_len=512`、`head_max_len=256`、BF16 训练配置和温度校准参数。
- `tokenizer/`：3 个文件，共 3,604,966 bytes。
- `encoder/`：1 个文件，共 2,117 bytes，供 `AutoConfig.from_pretrained` 解析本地 encoder 配置。
- `example_request.json`：合法 JSON，1 个 choice 问题、3 个选项。
- `predict_example.py`：原生 Laya Torch/MLX 入口，使用模型目录作为本地 checkpoint 根目录。

Laya 的真实加载过程来自已安装 `laya 0.4.2` 源码：读取本地 `rl_agent_config.json`，用 `encoder/` 构造 ModernBERT，构造 decision head，再读取 `model.safetensors` 并严格加载全部权重；随后 `model.to(device).eval()`。本次设备检查显示模型参数设备集合为 `['npu:0']`，Slow Path 运行时参数 dtype 为 `torch.float32`。

## 4. 原始部署流程复盘

能够从代码、requirements、历史输出和 Profiling 元数据确认的流程如下：

1. 激活 `.venvs/sharp-laya-npu`，加载 CANN 9.1.0 环境，设置项目临时目录和 pip cache。
2. 使用 `models/sharp-421m/` 作为本地 Laya checkpoint 根目录；没有重新下载权重。
3. `predict_example.py` 读取 `example_request.json`，创建 `laya.agent.Agent(root, device=..., compile=False)`，执行 `agent.predict(state, questions)`。
4. CPU 历史运行和本次复现使用 `--device cpu`。
5. NPU 历史 Slow Path 使用 `npu:0`；本次在调用入口前执行 `torch.backends.mha.set_fastpath_enabled(False)`，日志明确打印 `MHA fastpath enabled: False`，再进入同一个 `predict_example.py`。
6. `compile=False` 使 Laya 不启用 `torch.compile`；`fast`/TileLang 路径也没有启用。模型前向使用 Eager。
7. 历史 Profiling 由 `torch_npu.profiler` 采集。`profiler_info_0.json` 可确认活动为 CPU+NPU、`wait=0,warmup=0,active=1,repeat=1`、Level0、无 stack、无 memory；原始启动命令本身没有被保存，无法完全还原，故不编造命令。

可以直接复现的命令见第 9 节。以下命令只写入独立验证目录，不覆盖历史结果：

```bash
export PROJECT=/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu
source "$PROJECT/.venvs/sharp-laya-npu/bin/activate"
source /usr/local/Ascend/cann-9.1.0/set_env.sh
cd "$PROJECT"
python models/sharp-421m/predict_example.py \
  --backend torch --device cpu \
  --request models/sharp-421m/example_request.json \
  --output verification/20261026/cpu_result.json
```

NPU Slow Path 的实际复现包装器见 `verification/20261026/npu_slowpath_run.log`：它先设置 `torch.backends.mha.set_fastpath_enabled(False)`，再以 `--device npu:0` 调用原入口。

## 5. CPU/NPU 推理验证结果

| 检查项 | 验证方式 | 结果 | 证据 |
|---|---|---|---|
| 模型权重 | Safetensors 元数据、SHA-256、实际严格加载 | PASS | `model.safetensors`；`model_device_check.txt` |
| Python 环境 | 现有虚拟环境版本查询 | PASS | `env_check.txt` |
| torch_npu | `is_available`, device count/name/properties | PASS | `env_check.txt` |
| CPU 推理 | 原 `predict_example.py` 真实前向 | PASS | 退出码 0，31.063 s；`cpu_run.log` |
| NPU 推理 | 原入口 + `npu:0` + Slow Path 真实前向 | PASS | 退出码 0，17.756 s；`npu_slowpath_run.log` |
| 当前 CPU vs 历史 CPU | JSON 字段、choice、概率逐项比较 | PASS | 完全一致；`verification_summary.json` |
| 当前 NPU vs 历史 NPU 结果/Slow Path | JSON 字段、choice、概率逐项比较 | PASS | 与 `sharp_npu_result.json`、`sharp_npu_slowpath_result.json` 均完全一致；`verification_summary.json` |
| CPU vs NPU 输出一致性 | 相同输入/权重/前后处理逐项比较 | PASS（该样例） | choice 均为 3；最大概率绝对差 1e-4；无 NaN/Inf |
| 模型参数设备 | 加载后检查全部参数设备 | PASS | `param_devices=['npu:0']` |
| Transformer Fast Path | 运行前读取/设置全局 MHA fastpath 开关 | PASS（Slow Path 已确认） | `MHA fastpath enabled: False` |
| CPU fallback | AscendBridge Trace 关联 NPU activity 与搬运 | PARTIAL | `has_fallback=false`、`fallback_confidence=none`；只覆盖本次 trace |
| NPU Profiling | CSV、Trace、SQLite、Step 数据检查 | PASS | 1,667 Kernel；Step CSV 完整；AscendBridge direct profiling 输出 |
| AscendBridge | `benchmark_tool.py profiling` + `trace` 实际调用 | PASS（适用入口） | `ascendbridge_profiling_direct.json`、`ascendbridge_trace.json` |
| 标准 adaptation 环境重建检查 | `adaptations/<name>` 专用 `verify_environment.py` | NOT APPLICABLE | 项目不是标准 adaptation，且该检查会重建环境 |

当前 CPU 与 NPU 的实际输出为：

- CPU：choice `3`，probabilities `{1: 0.2513, 2: 0.3389, 3: 0.4097}`。
- NPU Slow Path：choice `3`，probabilities `{1: 0.2512, 2: 0.3389, 3: 0.4098}`。
- 最大绝对概率差：`0.0001`；相对差最大约 `0.0398%`；confidence 与 answer_confidence 差 `0.0001`。
- 输出 JSON 结构、字段和 usage 结构一致；没有 logits，因此没有 logits 级别比较。

## 6. Profiling 数据验证

原始会话目录为 `profiles/sharp-slowpath/*/ASCEND_PROFILER_OUTPUT/`，目录名和日志显示会话在 2026-10-26 18:28 左右采集。Profiler metadata 显示 `torch_npu 2.12.0`、CANN 9.1.0、rank 0、CPU+NPU、单个 active step、Level0。

AscendBridge 直接解析命令为：

```bash
python /home/naie/.local/share/ascendbridge/repo/benchmark/scripts/benchmark_tool.py \
  profiling profiles/sharp-slowpath/<session>/ASCEND_PROFILER_OUTPUT --deep -j
```

该命令退出码为 0，并识别 `step_trace_time.csv`、`kernel_details.csv`、`trace_view.json` 和 `analysis.db`。它报告 `api_statistic.csv` 缺失，且 CANN 9.1 的 `analysis.db` 只有 `StepTraceTime` 表；因此 Kernel 统计以 CSV 为准，SQLite operator 深度统计记为不可用。

关键统计：

- Kernel 总记录：1,667。
- 不同 Kernel 名称：59。
- Kernel Duration 累计：15,196.82 μs（15.19682 ms）。
- Step：1；Stage 34.6595 ms；Computing 15.19682 ms；Preparing 3.11975 ms；Communication 0；Free 19.46264 ms。
- Task 记录：1,676；其中 `KERNEL_AIVEC` 1,449、`KERNEL_AICORE` 184、`KERNEL_MIX_AIV` 32、`KERNEL_MIX_AIC` 2、`MEMCPY_ASYNC` 4、事件记录/等待 5。
- `MEMCPY_ASYNC` 共 4 次，累计 5.18 μs；这与 Trace 工具统计的 3 次 H2D frontend 事件不是同一统计口径。

按 Kernel Duration 累计的 Top 10：

| Kernel | 调用次数 | 累计 μs | 平均 μs |
|---|---:|---:|---:|
| `aclnnMatmul_MatMulCommon_MatMulV2` | 112 | 2565.40 | 22.905 |
| `aclnnCat_TransposeAiCore_Transpose` | 112 | 1586.24 | 14.163 |
| `aclnnAdd_AddAiCore_Add` | 145 | 1061.66 | 7.322 |
| `aclnnLayerNormWithImplMode_LayerNormV3WithImplMode_LayerNormV3` | 62 | 986.28 | 15.908 |
| `aclnnNeg_TransposeAiCore_Transpose` | 56 | 980.30 | 17.505 |
| `aclnnMul_MulAiCore_Mul` | 141 | 874.02 | 6.199 |
| `aclnnSoftmax_SoftmaxAiCore_SoftmaxV2` | 30 | 687.82 | 22.927 |
| `aclnnSWhere_SelectV2AiCore_SelectV2` | 28 | 669.70 | 23.918 |
| `aclnnInplaceCopy_TransposeAiCore_Transpose` | 30 | 564.84 | 18.828 |
| `aclnnMuls_MulAiCore_Mul` | 112 | 434.18 | 3.877 |

按单次平均 Duration 的 Top 10、全部 Kernel 统计、Trace 统计和原始文件清单见 `verification/20261026/verification_summary.json` 及 `ascendbridge_trace.json`。

这些 Kernel/Step 时间只描述采样窗口中的设备活动，不能当作端到端 17.756 s 推理耗时；后者包含 Python 启动、模型构造/权重加载、tokenization、前后处理和同步。

## 7. AscendBridge 验证详情

本次实际使用的 AscendBridge 能力：

1. 阅读 AscendBridge v2.5 README、适配/验证说明和 `benchmark-analysis`/profiling skill。
2. 运行 `benchmark/scripts/benchmark_tool.py profiling ... --deep -j`，成功解析直接的 `ASCEND_PROFILER_OUTPUT`，并记录缺失输入和 CANN 9.1 SQLite schema 限制。
3. 运行 `benchmark/scripts/benchmark_tool.py trace trace_view.json -j`，获得 NPU/CPU op 分类、H2D/D2H、fallback 证据和置信等级。

本次没有适用或没有使用的标准入口：

- `adaptation/scripts/verify_environment.py`：面向标准 adaptation 隔离重建，不能直接接受 `models/sharp-421m`，且会同步/创建 `.venv`；按约束不调用。
- `benchmark_tool.py compare`：只接受标准 benchmark 的 `.pt` 输出格式；SHARP 原生输出是 Laya JSON，不能把 JSON 改名或伪装为 `.pt`，因此使用原生 JSON 数值比较完成等价检查。
- AscendBridge 标准 adaptation/optimization 流程：本阶段明确不迁移、不改代码、不优化。

Trace 结果的关键字段：`npu_ops=2821`、`cpu_ops=4161`、`h2d_count=3`、`d2h_count=0`、`fallback_ops=[]`、`suspected_fallback_ops=[]`、`has_fallback=false`、`fallback_confidence=none`。工具同时把 `linear`、`scaled_dot_product_attention` 归为 CPU dispatch entry，把 `matmul`、`layernorm`、`scaled_dot_product_attention_math` 等归为 NPU compute；CPU frontend 事件本身不被当作 fallback。

## 8. 已知问题与限制

- Transformer Encoder 的 Fast Path 在本次 NPU 运行中被显式关闭。Slow Path 的机制是 `torch.backends.mha.set_fastpath_enabled(False)`，从 `nn.TransformerEncoderLayer` 的 fused fast path 转到 Python/Eager 路径；Laya 自定义 `_DynamicMultiheadAttention` 最终调用 `F.scaled_dot_product_attention`。这解释了当前运行使用的替代路径。
- 现有历史日志保存了 Fast Path 开关为 False 和 allocator warning，但没有保存 Fast Path 开启时的完整失败堆栈。因此“此前问题的精确首次失败算子”无法从现有证据完全还原。
- 当前 Trace 没有已确认 fallback，也没有 D2H，但 `fallback_confidence=none` 只表示这份 trace 没有足够证据确认 fallback，不代表所有输入 shape、dtype 或其他路径都没有 fallback。
- CPU trace 中有大量 frontend dispatch/lightweight 操作；它们不能单独证明计算在 CPU 上执行。当前采样中的 NPU activity 和 Kernel CSV 是真实 NPU 计算证据。
- CPU/NPU 只验证了同一个合成请求；没有 logits、批量样本、随机种子矩阵或完整数据集精度评测，不能外推到完整模型精度。
- `api_statistic.csv` 不存在，AscendBridge profiling 的 API 汇总为空；SQLite `analysis.db` 没有 operator 表，深度 operator 汇总不可用。
- 端到端运行依赖当前虚拟环境、CANN 9.1.0、torch_npu 2.12.0、可见 NPU 和本地模型目录；没有创建新的隔离环境。
- 当前没有批量推理验证，也没有 HTTP API 服务、服务生命周期、并发、健康检查或稳定性验收。
- 本阶段没有做性能优化、算子替换、图模式下沉或服务化部署。

## 9. 完整复现指南

无需下载模型或安装依赖：

```bash
export PROJECT=/home/work/user-job-dir/app/slai/user-fenfenhzong/finance_npu
source "$PROJECT/.venvs/sharp-laya-npu/bin/activate"
source /usr/local/Ascend/cann-9.1.0/set_env.sh
mkdir -p "$PROJECT/.tmp" "$PROJECT/.pip-cache" "$PROJECT/verification/20261026"
export TMPDIR="$PROJECT/.tmp"
export PIP_CACHE_DIR="$PROJECT/.pip-cache"
cd "$PROJECT"
```

CPU：

```bash
python models/sharp-421m/predict_example.py \
  --backend torch --device cpu \
  --request models/sharp-421m/example_request.json \
  --output verification/20261026/cpu_result.json
```

NPU Slow Path（保持原模型代码不变）：

```bash
python - <<'PY'
import runpy, sys, torch, torch_npu
torch.backends.mha.set_fastpath_enabled(False)
print("MHA fastpath enabled:", torch.backends.mha.get_fastpath_enabled())
sys.argv = [
    "predict_example.py", "--backend", "torch", "--device", "npu:0",
    "--request", "models/sharp-421m/example_request.json",
    "--output", "verification/20261026/npu_slowpath_result.json",
]
runpy.run_path("models/sharp-421m/predict_example.py", run_name="__main__")
PY
```

结果比较：

```bash
python - <<'PY'
import json
cpu=json.load(open("verification/20261026/cpu_result.json"))
npu=json.load(open("verification/20261026/npu_slowpath_result.json"))
a=cpu["answers"]["decision01"]; b=npu["answers"]["decision01"]
print("choice", a["choice"], b["choice"])
print("max_abs_probability_diff", max(abs(a["probabilities"][k]-b["probabilities"][k]) for k in a["probabilities"]))
PY
```

已有 Profiling 只读分析：

```bash
P=$(find profiles/sharp-slowpath -type d -name ASCEND_PROFILER_OUTPUT -print -quit)
python /home/naie/.local/share/ascendbridge/repo/benchmark/scripts/benchmark_tool.py profiling "$P" --deep -j
python /home/naie/.local/share/ascendbridge/repo/benchmark/scripts/benchmark_tool.py trace "$P/trace_view.json" -j
```

## 10. 最终结论

| Level | 判断 | 证据与未满足条件 |
|---|---|---|
| Level 1：环境可用 | **PASS** | PyTorch、torch_npu、CANN 9.1.0 和 `Ascend910_9382` 可初始化；16 个 NPU 可见；设备健康 OK。 |
| Level 2：模型可运行 | **PASS** | 421M 完整 safetensors 严格加载；CPU 和 `npu:0` Slow Path 均完成真实单样例前向，退出码均为 0。 |
| Level 3：结果已验证 | **PARTIAL** | 当前样例 CPU/NPU choice 一致，概率最大绝对差 1e-4，并有 1,667 条 NPU Kernel 与 AscendBridge Trace 证据；但只有单样例、无 logits/批量/完整精度集。 |
| Level 4：工程化服务已部署 | **FAIL** | 只有本地 Python 推理入口；没有 HTTP API、服务生命周期、并发、健康检查或稳定性验收。 |

综合判断：SHARP-421M 现有部署已经真实达到“可复现的本地 Ascend NPU Eager 推理”状态，单样例 CPU/NPU 结果和真实 NPU 执行证据相互吻合；CPU fallback 在本次 Slow Path trace 中没有被确认，但证据边界不支持对所有输入路径作绝对排除。工程化服务部署和完整精度验证仍未完成。
