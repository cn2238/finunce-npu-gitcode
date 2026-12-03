"""Run the existing MAS World/Brain lanes in independent Python processes.

Uses the supplied model endpoints without starting models or making choices.
Only transient World databases are local; experiment results stay in the run.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import subprocess
import sys
import threading
import time


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.chmod(0o600)
    temporary.replace(path)


def configure(mas: Path, tasks: Path, model_urls: str) -> None:
    os.environ.update(
        MAS_MAX_INITIAL_AGENTS="1000",
        MAS_BRAIN_MEMORY_ENABLED="0",
        MAS_SERVICE_AUTH_REQUIRED="false",
        MAS_READINESS_REQUIRE_DEPENDENCIES="0",
        MAS_RUNNER_TOKEN="",
        MAS_WORLD_CORE_BRAIN_DEADLINE_SECONDS="600",
        MAS_WORLD_CORE_BRAIN_TRANSPORT="grpc",
        MAS_PERSONA_TASKS_DIR=str(tasks),
        DECISION_MODEL_PROVIDER="laya",
        DECISION_MODEL_BASE_URL=model_urls,
        DECISION_MODEL_NAME="fin-laya-mlx-rlcd-2",
        DECISION_MODEL_LANG="en",
        DECISION_MODEL_MAX_LEN="2048",
        DECISION_MODEL_HEAD_MAX_LEN="1024",
        # Ascend FP32 requests can occasionally exceed the historical
        # per-request default while eight lanes share the model replicas.
        DECISION_MODEL_TIMEOUT_SECONDS="600",
        DECISION_MODEL_RETRY_UNANSWERED="1",
    )
    for name in (
        "MAS_WORLD_CORE_COMMIT_DB_PATH", "MAS_WORLD_CORE_EVENT_DB_PATH",
        "MAS_WORLD_CORE_RECOVERY_DB_PATH", "MAS_WORLD_OUTBOX_SOURCE_DATABASE_URL",
    ):
        os.environ.pop(name, None)
    sys.path[:0] = [str(mas), str(mas / "src")]


def lane(args, stopped: threading.Event) -> None:
    state = args.state_root / f"lane-{args.lane_index:02d}"
    if (state / "world-commit.sqlite3").exists():
        raise RuntimeError(f"Fresh parallel lane database required: {state}")
    state.mkdir(parents=True, exist_ok=True)
    configure(args.mas, args.run / "tasks", args.model_urls)
    from examples.persona_choice.demo import build_world, environment, serve_brain, serve_world

    with ExitStack() as stack:
        stack.enter_context(environment("MAS_PERSONA_TASKS_DIR", str(args.run / "tasks")))
        brain = stack.enter_context(serve_brain(1000, 600))
        app = build_world(state, brain, store_backend="sqlite")
        client = stack.enter_context(serve_world(state, brain, app=app))
        world = str(client.base_url).rstrip("/")
        write_json(state / "ready.json", {
            "lane": args.lane_index, "pid": os.getpid(), "world": world,
            "source": str(state / "world-commit.sqlite3"),
        })
        print(f"MAS_PARALLEL_LANE_READY lane={args.lane_index} pid={os.getpid()} world={world}", flush=True)
        while not stopped.wait(1):
            pass


def parent(args, stopped: threading.Event) -> None:
    args.state_root.mkdir(parents=True, exist_ok=True)
    required_bytes = args.lanes * 768 * 1024 ** 2
    if shutil.disk_usage(args.state_root).free < required_bytes:
        raise RuntimeError("Selected state directory needs at least 768 MiB free per lane")
    config = args.run / args.config_name
    # Refuse a duplicate launcher, without touching existing World/Brain services.
    if config.exists():
        previous = json.loads(config.read_text())
        pid = previous.get("launcher_pid")
        if pid:
            try:
                os.kill(int(pid), 0)
            except ProcessLookupError:
                pass
            else:
                raise RuntimeError(f"Parallel lane launcher already alive: {pid}")
    children = []
    try:
        for index in range(1, args.lanes + 1):
            if (args.state_root / f"lane-{index:02d}" / "world-commit.sqlite3").exists():
                raise RuntimeError(f"Existing parallel lane state must be handled explicitly: lane-{index:02d}")
            command = [sys.executable, "-u", str(Path(__file__).resolve()),
                       "--run", str(args.run), "--mas", str(args.mas),
                       "--state-root", str(args.state_root), "--lane-index", str(index),
                       "--model-urls", args.model_urls]
            children.append(subprocess.Popen(command, start_new_session=True))
        deadline = time.monotonic() + 90
        records = []
        while time.monotonic() < deadline and not stopped.is_set():
            if any(child.poll() is not None for child in children):
                raise RuntimeError("Parallel World/Brain child exited during startup")
            files = [args.state_root / f"lane-{i:02d}" / "ready.json" for i in range(1, args.lanes + 1)]
            if all(path.exists() for path in files):
                records = [json.loads(path.read_text()) for path in files]
                if [record["pid"] for record in records] != [child.pid for child in children]:
                    raise RuntimeError("Lane readiness does not belong to this launcher")
                break
            stopped.wait(0.2)
        if not records:
            if stopped.is_set():
                return
            raise TimeoutError("Native parallel MAS lanes did not become ready within 90 seconds")
        write_json(config, {
            "worlds": [record["world"] for record in records],
            "world_sources": {record["world"]: record["source"] for record in records},
            "token": "", "launcher_pid": os.getpid(),
            "lane_pids": [child.pid for child in children],
            "state_root": str(args.state_root),
        })
        print(f"MAS_PARALLEL_LANES_READY lanes={args.lanes} pid={os.getpid()} config={config}", flush=True)
        while not stopped.wait(1):
            if any(child.poll() is not None for child in children):
                raise RuntimeError("A parallel World/Brain child stopped; stop submitting new windows")
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        deadline = time.monotonic() + 25
        for child in children:
            try:
                child.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
        print("This RUN's parallel World/Brain lanes stopped.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--mas", type=Path,
                        default=Path(__file__).resolve().parents[1] / "vendor/MAS_Engine_Microservice")
    parser.add_argument("--model-urls", required=True,
                        help="Comma-separated healthy /predict service base URLs")
    parser.add_argument("--lanes", type=int, default=6)
    parser.add_argument("--state-root", type=Path)
    parser.add_argument("--lane-index", type=int)
    parser.add_argument("--config-name", default="lanes_parallel.json")
    args = parser.parse_args()
    args.state_root = args.state_root or args.run / "mas-state"
    urls = args.model_urls.split(",")
    if not urls or len(set(urls)) != len(urls) or any(
            not url.startswith("http://127.0.0.1:") for url in urls):
        parser.error("Use distinct loopback model service base URLs")
    args.run, args.mas, args.state_root = args.run.resolve(), args.mas.resolve(), args.state_root.resolve()
    if Path(args.config_name).name != args.config_name:
        parser.error("--config-name must be a filename within the existing run directory")
    if not 1 <= args.lanes <= 8 or (args.lane_index is not None and not 1 <= args.lane_index <= 8):
        parser.error("lane counts and indices must be between 1 and 8")
    if not (args.mas / "examples/persona_choice/demo.py").is_file() or not (args.run / "tasks").is_dir():
        parser.error("Bundled MAS demo and the prepared RUN task directory are required")
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, hard), hard))
    os.umask(0o077)
    stopped = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stopped.set())
    if args.lane_index is not None:
        lane(args, stopped)
    else:
        parent(args, stopped)


if __name__ == "__main__":
    main()
