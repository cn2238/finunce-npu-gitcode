"""Run one assigned shard interval using existing MAS and financial pipeline.

Input/ledger CPU work overlaps inference; this script starts no model or service.
Partition completion never means the global 2M/4M experiment is complete.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait, FIRST_COMPLETED
from functools import partial
import fcntl
from itertools import islice
import json
import os
import resource
from pathlib import Path
import subprocess
import sys
import time

SIZE, TOTAL, ALIAS = 1000, 2_000_000, "fin-laya-mlx-rlcd-2"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def record_timing(settings, phase, started, *, shard=None, status="ok", error=None):
    """Append one phase timing record for the rerun report.

    The file is append-only and shared by the supervisor's worker processes.  A
    short advisory lock keeps concurrent JSON lines intact without affecting the
    experiment's scheduling or result files.
    """
    record = {
        "phase": phase,
        "shard": shard,
        "status": status,
        "started_unix": started[0],
        "ended_unix": time.time(),
        "duration_seconds": round(time.monotonic() - started[1], 6),
        "pid": os.getpid(),
    }
    if error is not None:
        record["error"] = error
    path = Path(settings["run"]) / "timing_events.jsonl"
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def timing_start():
    return time.time(), time.monotonic()


def imports(settings):
    run = Path(settings["run"])
    for path in (run / "consumer_credit_oneshot",):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def check_summary(summary):
    if (summary["has_errors"] or summary["complete_pairs"] != summary["households"]
        or summary["completed_accounting_results"] != 2 * summary["households"]
        or summary["accounting_failed_results"]
        or summary["engine_usage_counts"].get("truncated_inputs", 0)
        or summary["engine_usage_counts"].get("state_tokens_dropped", 0)):
        raise RuntimeError("Failed shard requires targeted repair, not a skip: " + summary["shard_name"])


def _prepare_one(item):
    index, households, persona, config, seed, settings = item
    imports(settings)
    from consumer_credit.scale_batches import prepare_batch, finalize_batch
    run = Path(settings["run"])
    shard = run / "shards" / f"cc{index:06d}"
    if shard.exists():
        descriptor = read(shard / "batch.json")
        if descriptor["state"] == "finalized":
            check_summary(read(shard / "summary.json"))
            finalize_batch(shard, [], read(run / "model_metadata.json"), verify_compression=False)
            return descriptor
        if descriptor["state"] == "prepared":
            return descriptor
        raise RuntimeError("Interrupted preparation requires inspection: " + shard.name)
    return prepare_batch(households, shard, run / "tasks", ALIAS, persona,
        mas_root=settings["mas"], mas_python=settings["mas_python"],
        batch_size=1000, config=config, seed=seed)


def prepare_one(item):
    index, _households, _persona, _config, _seed, settings = item
    started = timing_start()
    try:
        result = _prepare_one(item)
    except Exception as error:
        record_timing(settings, "prepare", started, shard=index,
                      status="error", error=type(error).__name__ + ": " + str(error))
        raise
    record_timing(settings, "prepare", started, shard=index)
    return result


def _finalize_one(item):
    index, settings = item
    imports(settings)
    from consumer_credit.scale_batches import finalize_batch
    run = Path(settings["run"])
    shard = run / "shards" / f"cc{index:06d}"
    descriptor = read(shard / "batch.json")
    paths = [run / "engine-results" / name for name in descriptor["task_files"]]
    summary = finalize_batch(shard, paths, read(run / "model_metadata.json"),
        keep_monthly_ledger=index == 1, verify_compression=False)
    check_summary(summary)
    for path in paths:
        if path.is_symlink() or path.resolve().parent != (run / "engine-results").resolve():
            raise RuntimeError("Unexpected own runner-result cleanup target")
        path.unlink(missing_ok=True)
    return summary


def finalize_one(item):
    index, settings = item
    started = timing_start()
    try:
        result = _finalize_one(item)
    except Exception as error:
        record_timing(settings, "finalize", started, shard=index,
                      status="error", error=type(error).__name__ + ": " + str(error))
        raise
    record_timing(settings, "finalize", started, shard=index)
    return result


def _runner_one(index, world, settings):
    run = Path(settings["run"])
    lanes = read(settings["worlds_config"])
    environment = dict(os.environ)
    environment["MAS_RUNNER_TOKEN"] = lanes.get("token", "")
    reader = lanes.get("reader_url")
    if reader:
        environment["MAS_WORLD_OUTBOX_SOURCE_DATABASE_URL"] = reader
    else:
        environment.pop("MAS_WORLD_OUTBOX_SOURCE_DATABASE_URL", None)
    command = [settings["mas_python"], "-m", "examples.persona_choice.run_batches",
        "--world", world, "--tasks-dir", str(run / "tasks"), "--batches", f"cc{index:06d}_",
        "--out", str(run / "engine-results"), "--deadline", "600", "--retries", "2"]
    # AT uses its original shared PG reader. Each CCI World has its own SQLite
    # file, supplied to the same existing runner; no new export/engine protocol.
    world_source = (lanes.get("world_sources") or {}).get(world)
    if world_source:
        command += ["--source", str(world_source)]
    with (run / "logs" / f"runner_cc{index:06d}.log").open("a", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=settings["mas"], env=environment,
                                stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"Existing MAS runner failed for cc{index:06d}: {result.returncode}")


def runner_one(index, world, settings):
    started = timing_start()
    try:
        result = _runner_one(index, world, settings)
    except Exception as error:
        record_timing(settings, "inference", started, shard=index,
                      status="error", error=type(error).__name__ + ": " + str(error))
        raise
    record_timing(settings, "inference", started, shard=index)
    return result


def main():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, hard), hard))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--mas", type=Path, required=True)
    parser.add_argument("--mas-python", required=True)
    parser.add_argument("--start-shard", type=int, required=True)
    parser.add_argument("--end-shard", type=int, required=True)
    parser.add_argument("--site", choices=["local", "at-ppo", "cci"], default="local")
    parser.add_argument("--cpu-workers", type=int, default=12)
    parser.add_argument("--retained-prefix-end", type=int,
                        help="Retain completed assigned interval before a separately assigned tail")
    parser.add_argument("--retained-prefix-start", type=int, default=1)
    parser.add_argument("--worlds-config", type=Path)
    args = parser.parse_args()
    if not (1 <= args.start_shard <= args.end_shard <= TOTAL // SIZE) or args.cpu_workers < 1:
        parser.error("Use valid shard boundaries and positive CPU workers")
    prefix_end = args.retained_prefix_end if args.retained_prefix_end is not None else args.start_shard - 1
    prefix_start = args.retained_prefix_start
    retain_prefix = args.site == "at-ppo" or args.retained_prefix_end is not None
    if not 0 <= prefix_end < args.start_shard:
        parser.error("Retained prefix must end before the assigned interval")
    if prefix_start < 1 or (retain_prefix and prefix_end and prefix_start > prefix_end):
        parser.error("Use a valid retained interval")
    run = args.run.resolve()
    settings = {"run": str(run), "mas": str(args.mas.resolve()), "mas_python": args.mas_python,
                "worlds_config": str((args.worlds_config or run / "lanes.json").resolve())}
    imports(settings)
    from consumer_credit.scale_batches import finalize_batch, aggregate_batches
    from consumer_credit.persona_parquet import iter_assigned_households
    from consumer_credit.persona_renderer import load_titles, render_persona
    started = time.monotonic()
    finished, prefix = set(), []
    aggregate = None
    partition_target = (args.end_shard - args.start_shard + 1) * SIZE
    run_baseline = None
    last_window = None
    speed = {}

    def speed_sample():
        return (time.monotonic(), len(finished) * 2 * SIZE,
                aggregate.get("engine_usage_counts", {}).get("input_tokens") if aggregate else None)

    def update_speed():
        nonlocal last_window, speed
        current = speed_sample()
        elapsed = current[0] - last_window[0]
        choices = current[1] - last_window[1]
        if elapsed > 0 and choices > 0:
            rate = choices / elapsed
            run_elapsed = current[0] - run_baseline[0]
            remaining = 2 * partition_target - current[1]
            speed = {
                "speed_scope": "all partition lanes; completed valid choices including input preparation, inference and ledger finalization; excludes retained results and prior repairs",
                "window_elapsed_seconds": round(elapsed, 3),
                "window_new_valid_choices": choices,
                "end_to_end_valid_choices_per_second": round(rate, 3),
                "end_to_end_input_tokens_per_second": None,
                "run_new_valid_choices": current[1] - run_baseline[1],
                "run_valid_choices_per_second": round((current[1] - run_baseline[1]) / run_elapsed, 3),
                "run_input_tokens_per_second": None,
                "partition_remaining_logical_decisions": remaining,
                "partition_remaining_seconds_at_window_speed": round(remaining / rate, 1),
                "speed_updated_unix": time.time(),
            }
            if current[2] is not None and last_window[2] is not None:
                speed["window_new_input_tokens"] = current[2] - last_window[2]
                speed["end_to_end_input_tokens_per_second"] = round((current[2] - last_window[2]) / elapsed, 3)
            if current[2] is not None and run_baseline[2] is not None:
                speed["run_input_tokens_per_second"] = round((current[2] - run_baseline[2]) / run_elapsed, 3)
        last_window = current

    def progress(phase, **extra):
        completed = (len(prefix) + len(finished)) * SIZE
        value = {"run_name": 'consumer_credit_2m_private_mlx_20261013', "phase": phase,
            "site": args.site, "updated_unix": time.time(), "supervisor_pid": os.getpid(),
            "target_households": TOTAL, "target_logical_decisions": 2 * TOTAL,
            "global_target_households": TOTAL, "global_target_logical_decisions": 2 * TOTAL,
            "completed_households": completed, "completed_logical_decisions": 2 * completed,
            "household_completion_percent": 100 * completed / TOTAL,
            "partition_start_shard": args.start_shard, "partition_end_shard": args.end_shard,
            "partition_target_households": partition_target, "partition_target_logical_decisions": 2 * partition_target,
            "partition_completed_households": len(finished) * SIZE,
            "partition_completed_logical_decisions": len(finished) * 2 * SIZE,
            "partition_completion_percent": 100 * len(finished) * SIZE / partition_target,
            "completed_households_coverage": "retained assigned interval plus completed current interval; other site's shards excluded",
            "aggregate_shard_start": prefix_start if retain_prefix and prefix_end else args.start_shard,
            "retained_prefix_start_shard": prefix_start if retain_prefix and prefix_end else 0,
            "retained_prefix_end_shard": prefix_end if retain_prefix else 0,
            "aggregate_shard_intervals": ([[prefix_start, prefix_end]] if retain_prefix and prefix_end else []) + [[args.start_shard, args.end_shard]],
            "aggregate_completed_shard_count": len(prefix) + len(finished),
            "complete_pairs": aggregate["complete_pairs"] if aggregate else 0,
            "valid_choices": aggregate["valid_choices"] if aggregate else 0,
            "elapsed_this_supervisor_seconds": round(time.monotonic() - started, 1),
            "main_experiment_complete": False, "supervisor_mode": "partition_overlap", **speed, **extra}
        write(run / "status.json", value)
        print(json.dumps(value, ensure_ascii=False), flush=True)

    def update_aggregate():
        nonlocal aggregate
        indices = prefix + sorted(finished)
        if indices:
            started = timing_start()
            try:
                aggregate = aggregate_batches([run / "shards" / f"cc{i:06d}" for i in indices], run / "aggregate_summary.json")
            except Exception as error:
                record_timing(settings, "aggregate", started, status="error",
                              error=type(error).__name__ + ": " + str(error))
                raise
            else:
                record_timing(settings, "aggregate", started,
                              status="ok")
            if aggregate["completed_accounting_results"] != 2 * len(indices) * SIZE:
                raise RuntimeError("Completed accounting coverage differs from retained shard choices")

    try:
        import pyarrow.parquet as pq
        inputs = run / "input"
        if pq.ParquetFile(inputs / "selected_2m.parquet").metadata.num_rows != TOTAL:
            raise RuntimeError("Retain exactly the original 2M selected input rows")
        lanes = read(settings["worlds_config"])
        worlds = lanes["worlds"]
        if not worlds or len(set(worlds)) != len(worlds):
            raise RuntimeError("Configure distinct existing World lanes")
        for directory in (run / "logs", run / "tasks", run / "engine-results", run / "shards"):
            directory.mkdir(parents=True, exist_ok=True)
        persona, config = read(run / "persona_metadata.json"), read(inputs / "pilot_config_en.json")
        model_metadata = read(run / "model_metadata.json")
        seed = model_metadata["seed"]
        # CCI deliberately never expects shards belonging to the AT prefix.
        indices_to_scan = list(range(prefix_start, prefix_end + 1)) if retain_prefix else []
        indices_to_scan += list(range(args.start_shard, args.end_shard + 1))
        for index in indices_to_scan:
            shard = run / "shards" / f"cc{index:06d}"
            if not (shard / "batch.json").exists():
                if index < args.start_shard:
                    raise RuntimeError("Retained assigned interval is missing: " + shard.name)
                continue
            descriptor = read(shard / "batch.json")
            if descriptor["state"] == "finalized":
                check_summary(read(shard / "summary.json"))
                finalize_batch(shard, [], model_metadata, verify_compression=False)
                if index < args.start_shard:
                    prefix.append(index)
                else:
                    finished.add(index)
            elif index < args.start_shard:
                raise RuntimeError("Retained assigned interval is not finalized: " + shard.name)
        update_aggregate()
        run_baseline = last_window = speed_sample()
        if aggregate is None:
            # No retained shards means both token and choice counters start at zero.
            run_baseline = last_window = (run_baseline[0], 0, 0)
        progress("partition_resuming", worlds=len(worlds), cpu_workers=args.cpu_workers)
        if len(finished) * SIZE == partition_target:
            progress("partition_complete", partition_complete=True)
            return 0
        next_index = args.start_shard
        while next_index in finished:
            next_index += 1
        renderer = partial(render_persona, titles=load_titles(inputs / "gb6565_2015_titles.csv"))
        start_row = (next_index - 1) * SIZE
        stream = iter_assigned_households(inputs / "selected_2m.parquet", read(inputs / "manifest.json"),
                                         renderer, batch_size=4096, start_row=start_row)
        stream = islice(stream, args.end_shard * SIZE - start_row)
        pending_ledgers = []
        with ProcessPoolExecutor(max_workers=args.cpu_workers) as cpu, ThreadPoolExecutor(max_workers=len(worlds)) as inference:
            def next_window():
                nonlocal next_index
                if next_index > args.end_shard:
                    return None
                indices = list(range(next_index, min(next_index + len(worlds), args.end_shard + 1)))
                futures = []
                for index in indices:
                    households = list(islice(stream, SIZE))
                    if len(households) != SIZE:
                        raise RuntimeError("Original selected persona stream ended early")
                    futures.append(cpu.submit(prepare_one, (index, households, persona, config, seed, settings)))
                next_index = indices[-1] + 1
                return indices, futures

            def collect_ledgers(block=False):
                while pending_ledgers:
                    indices, futures = pending_ledgers[0]
                    if not block and not all(f.done() for f in futures):
                        break
                    for index, future in zip(indices, futures):
                        check_summary(future.result())
                        finished.add(index)
                    pending_ledgers.pop(0)
                    update_aggregate()
                    update_speed()
                    progress("window_complete")

            prepared = next_window()
            while prepared:
                indices, preparation = prepared
                descriptors = [future.result() for future in preparation]
                jobs = [inference.submit(runner_one, index, worlds[lane], settings)
                    for lane, (index, descriptor) in enumerate(zip(indices, descriptors)) if descriptor["state"] != "finalized"]
                following = next_window()
                progress("partition_inference", active_shards=indices,
                    prefetch_shards=following[0] if following else [], ledger_shards=[x[0] for x in pending_ledgers])
                pending = set(jobs)
                while pending:
                    done, pending = wait(pending, timeout=5, return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()
                    collect_ledgers()
                pending_ledgers.append((indices, [cpu.submit(finalize_one, (index, settings)) for index in indices]))
                collect_ledgers()
                prepared = following
            collect_ledgers(block=True)
        progress("partition_complete", partition_complete=True)
        return 0
    except Exception as error:
        progress("needs_attention", error_type=type(error).__name__, error=str(error))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
