"""Start, inspect or stop only this RUN's ordinary MLX HTTP service processes."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import shlex
import socket
import subprocess
import sys
import time
import urllib.request

from download_model import validate_model


DEFAULT_NPU_PYTHON = Path(
    "/SharePath/user-fenfenzhong/kaixuan-bak/user-fenfenhzong/finance_npu"
    "/.venvs/sharp-laya-npu/bin/python"
)
DEFAULT_CANN_ENV = Path("/usr/local/Ascend/ascend-toolkit/set_env.sh")


def read_config(run: Path) -> dict:
    path = run / "model_services.json"
    return json.loads(path.read_text()) if path.is_file() else {"replicas": []}


def owned_process(record: dict) -> bool:
    """Check normal process arguments before using a saved PID."""
    pid = record.get("pid")
    if not isinstance(pid, int) or pid <= 1:
        return False
    proc = Path("/proc") / str(pid)
    try:
        stat = (proc / "stat").read_text()
        if stat.rsplit(")", 1)[1].split()[0] == "Z":
            return False
        args = [value.decode() for value in (proc / "cmdline").read_bytes().split(b"\0") if value]
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return False
    def option(name: str) -> str | None:
        try:
            return args[args.index(name) + 1]
        except (ValueError, IndexError):
            return None
    return (record.get("adapter") in args
            and option("--model") == record.get("model_dir")
            and option("--port") == str(record.get("port"))
            and option("--alias") == "fin-laya-mlx-rlcd-2")


def stop_records(records: list[dict]) -> int:
    targets = [record for record in records if owned_process(record)]
    for record in targets:
        try:
            os.kill(record["pid"], signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 20
    while any(owned_process(record) for record in targets) and time.monotonic() < deadline:
        time.sleep(0.1)
    for record in targets:
        if owned_process(record):
            try:
                os.kill(record["pid"], signal.SIGKILL)
            except ProcessLookupError:
                pass
    return len(targets)


def health(record: dict) -> dict:
    with urllib.request.urlopen(record["url"] + "/health", timeout=2) as response:
        status = json.load(response)
    if status.get("model") != "fin-laya-mlx-rlcd-2" or status.get("batch_size") != 16:
        raise RuntimeError("Endpoint does not match this experiment's model service")
    return status


def write_config(run: Path, records: list[dict]) -> None:
    path = run / "model_services.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"checkpoint": "rlcd-2", "batch_size": 16,
                                      "replicas": records}, indent=2) + "\n")
    temporary.chmod(0o600)
    temporary.replace(path)


def record_gpu_assignment(run: Path, gpus: list[int], backend: str | None = None) -> None:
    """Record the initial deployment before any shard metadata is produced."""
    path = run / "model_metadata.json"
    if not path.is_file() or any((run / "shards").glob("*/summary.json")):
        return
    metadata = json.loads(path.read_text())
    inference = metadata.setdefault("inference_config", {})
    inference["physical_gpus"] = gpus
    if backend == "npu":
        inference.update(
            backend="torch laya Agent through torch_npu Ascend NPU",
            precision="FP32",
            npu_device="npu:0 per service with ASCEND_RT_VISIBLE_DEVICES",
            model_service_adapter="ops/npu_predict_http.py",
        )
        inference.pop("mlx_cache_limit_bytes", None)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def start(args) -> None:
    if args.backend == "npu":
        return start_npu(args)
    if sys.platform != "linux":
        raise RuntimeError("Run the CUDA model services on Linux")
    if args.model is None:
        raise ValueError("Supply --model with the downloaded rlcd-2 MLX directory")
    run, model = args.run.resolve(), args.model.resolve()
    if not (run / "tasks").is_dir():
        raise ValueError("Create the new RUN with prepare_run.py first")
    validate_model(model)
    repo = Path(__file__).resolve().parents[1]
    runtime, adapter = repo / "vendor/laya-mlx", run / "ops/mlx_predict_http.py"
    if not (runtime / "laya_mlx/agent.py").is_file() or not adapter.is_file():
        raise ValueError("The bundled runtime or RUN adapter is missing")
    previous = read_config(run)
    if any(owned_process(record) for record in previous["replicas"]):
        raise RuntimeError("This RUN already has live model services; use status or stop first")
    gpus = [int(value.strip()) for value in args.gpus.split(",")]
    if not gpus or len(gpus) != len(set(gpus)) or any(gpu < 0 for gpu in gpus):
        raise ValueError("Use distinct nonnegative GPU indices")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    mapping = [value.strip() for value in visible.split(",")] if visible else None
    if mapping == ["-1"] or (mapping and any(gpu >= len(mapping) for gpu in gpus)):
        raise ValueError("GPU indices exceed the current CUDA_VISIBLE_DEVICES assignment")
    plans = []
    for index, gpu in enumerate(gpus):
        device = mapping[gpu] if mapping else str(gpu)
        port = args.port_base + index
        if not 1 <= port <= 65535:
            raise ValueError("Model service ports must be between 1 and 65535")
        free = subprocess.check_output(["nvidia-smi", "-i", device,
            "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip()
        if int(free) < args.min_free_mib:
            raise RuntimeError(f"Assigned GPU {gpu} has less than {args.min_free_mib} MiB free")
        with socket.socket() as connection:
            if connection.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"Port {port} is occupied; choose another --port-base")
        plans.append((gpu, device, port))
    records, children = [], []
    ready = False
    try:
        for gpu, device, port in plans:
            environment = dict(os.environ)
            environment.update(CUDA_VISIBLE_DEVICES=device, TOKENIZERS_PARALLELISM="false",
                OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
                MLX_CUDA_SDPA_CACHE_SIZE="4096", MLX_CUDA_GRAPH_CACHE_SIZE="16384")
            environment["PYTHONPATH"] = str(runtime) + (
                os.pathsep + environment["PYTHONPATH"] if environment.get("PYTHONPATH") else "")
            log_path = run / "logs" / f"model-gpu{gpu}.log"
            with log_path.open("a") as log:
                child = subprocess.Popen([sys.executable, "-u", str(adapter),
                    "--model", str(model), "--host", "127.0.0.1", "--port", str(port),
                    "--alias", "fin-laya-mlx-rlcd-2", "--batch-size", "16",
                    "--max-len", "2048", "--head-max-len", "1024",
                    "--option-max-tokens", "192"], env=environment,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True)
            children.append(child)
            records.append({"gpu": gpu, "pid": child.pid, "port": port,
                "url": f"http://127.0.0.1:{port}", "adapter": str(adapter),
                "model_dir": str(model), "log": str(log_path)})
            write_config(run, records)
        pending = list(records)
        deadline = time.monotonic() + args.ready_timeout
        while pending and time.monotonic() < deadline:
            if any(child.poll() is not None for child in children):
                raise RuntimeError("A model process exited; inspect this RUN's model-gpu logs")
            for record in list(pending):
                try:
                    health(record)
                    pending.remove(record)
                except (OSError, ValueError):
                    pass
            if pending:
                time.sleep(1)
        if pending:
            raise RuntimeError("Model readiness timed out; inspect this RUN's model-gpu logs")
        record_gpu_assignment(run, gpus)
        ready = True
        print(json.dumps({"ready": True, "replicas": len(records), "gpus": gpus,
                          "ports": [record["port"] for record in records]}))
    finally:
        if not ready:
            stop_records(records)
            for child in children:
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass


def start_npu(args) -> None:
    """Start one torch_npu service per assigned Ascend device."""
    run = args.run.resolve()
    model = args.model.resolve() if args.model is not None else None
    if model is None:
        raise ValueError("Supply --model with the converted NPU checkpoint directory")
    if not (run / "tasks").is_dir():
        raise ValueError("Create the new RUN with prepare_run.py first")
    required = ("model.safetensors", "rl_agent_config.json", "tokenizer", "encoder")
    missing = [name for name in required if not (model / name).exists()]
    if missing:
        raise ValueError("Missing converted checkpoint files: " + ", ".join(missing))
    # Keep the venv launcher symlink intact.  Resolving it points at the base
    # interpreter and drops the venv's site-packages, including torch.
    python = Path(args.npu_python)
    cann_env = Path(args.cann_env).resolve()
    if not python.is_file():
        raise ValueError(f"NPU Python executable does not exist: {python}")
    if not cann_env.is_file():
        raise ValueError(f"CANN environment script does not exist: {cann_env}")
    previous = read_config(run)
    if any(owned_process(record) for record in previous["replicas"]):
        raise RuntimeError("This RUN already has live model services; use status or stop first")
    gpus = [int(value.strip()) for value in args.gpus.split(",")]
    if not gpus or len(gpus) != len(set(gpus)) or any(gpu < 0 for gpu in gpus):
        raise ValueError("Use distinct nonnegative NPU indices")

    adapter = run / "ops/npu_predict_http.py"
    if not adapter.is_file():
        adapter = Path(__file__).resolve().with_name("npu_predict_http.py")
    if not adapter.is_file():
        raise ValueError("The NPU HTTP adapter is missing")
    # Materialize the CANN environment once in the launcher.  Keeping the
    # service itself as the direct child makes the saved PID and ownership
    # checks reliable across bash versions.
    base_environment = dict(os.environ)
    raw_environment = subprocess.check_output(
        ["bash", "-lc", "source %s && env -0" % shlex.quote(str(cann_env))],
        env=base_environment)
    cann_environment = {}
    for entry in raw_environment.split(b"\0"):
        if entry and b"=" in entry:
            name, value = entry.split(b"=", 1)
            cann_environment[name.decode()] = value.decode()
    venv_sites = list(python.parent.parent.glob("lib/python*/site-packages"))
    if venv_sites:
        cann_environment["PYTHONPATH"] = str(venv_sites[0]) + os.pathsep + cann_environment.get("PYTHONPATH", "")
    cann_environment.pop("PYTHONHOME", None)
    plans = []
    for index, gpu in enumerate(gpus):
        port = args.port_base + index
        if not 1 <= port <= 65535:
            raise ValueError("Model service ports must be between 1 and 65535")
        with socket.socket() as connection:
            if connection.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"Port {port} is occupied; choose another --port-base")
        plans.append((gpu, port))

    records, children = [], []
    ready = False
    try:
        for gpu, port in plans:
            environment = dict(cann_environment)
            environment.update(ASCEND_RT_VISIBLE_DEVICES=str(gpu),
                               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4",
                               OPENBLAS_NUM_THREADS="4")
            log_path = run / "logs" / f"model-gpu{gpu}.log"
            command = [str(python), "-u", str(adapter), "--model", str(model),
                       "--device", "npu:0", "--host", "127.0.0.1", "--port", str(port),
                       "--alias", "fin-laya-mlx-rlcd-2", "--batch-size", "16",
                       "--max-len", "2048", "--head-max-len", "1024",
                       "--option-max-tokens", "192"]
            with log_path.open("a") as log:
                child = subprocess.Popen(command, env=environment,
                                          stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                          start_new_session=True)
            children.append(child)
            records.append({"gpu": gpu, "pid": child.pid, "port": port,
                            "url": f"http://127.0.0.1:{port}", "adapter": str(adapter),
                            "model_dir": str(model), "log": str(log_path),
                            "backend": "npu", "device": "npu:0"})
            write_config(run, records)
        pending = list(records)
        deadline = time.monotonic() + args.ready_timeout
        while pending and time.monotonic() < deadline:
            if any(child.poll() is not None for child in children):
                raise RuntimeError("A NPU model process exited; inspect this RUN's model-gpu logs")
            for record in list(pending):
                try:
                    health(record)
                    pending.remove(record)
                except (OSError, ValueError):
                    pass
            if pending:
                time.sleep(1)
        if pending:
            raise RuntimeError("NPU model readiness timed out; inspect this RUN's model-gpu logs")
        record_gpu_assignment(run, gpus, backend="npu")
        ready = True
        print(json.dumps({"ready": True, "backend": "npu", "replicas": len(records),
                          "gpus": gpus, "ports": [record["port"] for record in records]}))
    finally:
        if not ready:
            stop_records(records)
            for child in children:
                try:
                    child.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "status", "stop"), nargs="?", default="start")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--backend", choices=("mlx", "npu"), default="mlx")
    parser.add_argument("--gpus", default="0,1,2,3,4,5",
                        help="Indices within the current CUDA_VISIBLE_DEVICES assignment")
    parser.add_argument("--port-base", type=int, default=18131)
    parser.add_argument("--min-free-mib", type=int, default=28000)
    parser.add_argument("--ready-timeout", type=int, default=300)
    parser.add_argument("--npu-python", default=str(DEFAULT_NPU_PYTHON))
    parser.add_argument("--cann-env", default=str(DEFAULT_CANN_ENV))
    args = parser.parse_args()
    args.run = args.run.resolve()
    if args.action == "start":
        start(args)
    elif args.action == "stop":
        print(json.dumps({"run": str(args.run), "stopped": stop_records(read_config(args.run)["replicas"])}))
    else:
        records = read_config(args.run)["replicas"]
        states = []
        for record in records:
            alive = owned_process(record)
            state = {"gpu": record.get("gpu"), "pid": record.get("pid"), "owned_process_alive": alive, "ready": False}
            if alive:
                try:
                    health(record); state["ready"] = True
                except (OSError, ValueError, RuntimeError):
                    pass
            states.append(state)
        print(json.dumps({"run": str(args.run), "replicas": states}))


if __name__ == "__main__":
    main()
