"""HTTP transport for the converted S²-MAS checkpoint on Ascend NPU.

The service keeps the public contract of ``mlx_predict_http.py``.  A single
worker owns the laya Agent because the NPU forward path is not thread-safe.
Requests are prepared independently, then their question rows are collated
into batches so requests with different option menus can share a forward pass.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, TimeoutError as FutureTimeoutError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import queue
import threading
import time
import uuid
from types import MethodType


def complete_build_sequence(common, tok, state, q, max_len=512, head_max_len=192,
                            option_order=None, truncate_left=False, state_ids=None,
                            return_stats=False, return_truncation_stats=False,
                            return_layout=False, option_max_tokens=192):
    """Build a complete question and reject every over-budget input.

    ``laya.common.build_sequence`` caps option text at 48 tokens and clips the
    state to the remaining context.  The experiment requires all option text
    and all persona tokens to reach the model, so this equivalent layout raises
    before a forward pass whenever either budget would be exceeded.
    """
    options = common.render_options(q)
    order = option_order if option_order is not None else list(range(len(options)))
    instruction = str(q["ins"]).replace(tok.mask_token, " ")
    head = tok("%s question: %s" % (q["t"], instruction),
               add_special_tokens=False)["input_ids"]
    option_ids = []
    for index in order:
        values = tok(" " + options[index].replace(tok.mask_token, " "),
                     add_special_tokens=False)["input_ids"]
        if len(values) > option_max_tokens:
            raise ValueError("complete option exceeds option_max_tokens: %d > %d"
                             % (len(values), option_max_tokens))
        option_ids.append([tok.mask_token_id] + values)
    if len(head) + sum(map(len, option_ids)) > head_max_len:
        raise ValueError("complete instructions/options exceed head_max_len: %d > %d"
                         % (len(head) + sum(map(len, option_ids)), head_max_len))

    prefix = [tok.cls_token_id] + head + [tok.sep_token_id]
    markers = []
    for values in option_ids:
        markers.append(len(prefix))
        prefix.extend(values)
    prefix.append(tok.sep_token_id)
    if state_ids is None:
        state_ids = common.encode_text(
            tok, common.serialize_state(state).replace(tok.mask_token, " "),
            add_special_tokens=False)["input_ids"]
    if len(prefix) + len(state_ids) + 1 > max_len:
        raise ValueError("complete persona/question input exceeds max_len: %d > %d"
                         % (len(prefix) + len(state_ids) + 1, max_len))

    ids = prefix + state_ids + [tok.sep_token_id]
    layout = common.parallel_layout(markers, len(prefix), len(ids)) if return_layout else None
    stats = {
        "options": len(option_ids),
        "options_distinct": len({tuple(values) for values in option_ids}),
        "tokens_per_option": None,
    }
    state_stats = {
        "state_tokens": len(state_ids),
        "state_tokens_used": len(state_ids),
        "state_tokens_dropped": 0,
        "truncated": False,
    }
    result = (ids, markers)
    if return_stats:
        result += (stats,)
    if return_truncation_stats:
        result += (state_stats,)
    if return_layout:
        result += (layout,)
    return result


def install_full_precision_decoder(agent_module, agent):
    """Decode probabilities from float64 logits without changing choice argmax."""
    def decode(self, logits, act, items, ids, internal, offset, lang=None):
        answers = {}
        raw_rows = agent_module._option_logits(logits, items, offset)
        for j, qid in enumerate(ids):
            row = offset + j
            q = internal[qid]
            k = len(items[j]["markers"])
            question_type = agent_module.QTYPES[q["t"]]
            temperature = self.temperature_by_options.get(
                agent_module.temp_bucket(question_type, k), self.temperature[question_type])
            if lang and lang.split("-")[0].lower() in self.lang_temperatures:
                lang_cfg = self.lang_temperatures[lang.split("-")[0].lower()]
                temperature = lang_cfg["temperature_by_options"].get(
                    agent_module.temp_bucket(question_type, k),
                    lang_cfg["temperature"][question_type])
            z = agent_module.np.asarray(raw_rows[j], dtype=agent_module.np.float64) / float(temperature)
            probabilities = agent_module.np.exp(z - z.max())
            probabilities /= probabilities.sum(dtype=agent_module.np.float64)
            if not agent_module.np.isfinite(probabilities).all():
                raise FloatingPointError("non-finite float64 choice probabilities")
            probabilities = agent_module.unpermute_probs(probabilities, q.get("option_order"))
            answer_confidence = agent_module.answer_confidence(probabilities, k)
            if getattr(self, "binning_map", None) and not (
                    lang and lang.split("-")[0].lower() in self.lang_temperatures):
                calibrated = round(agent_module.apply_binning_map(
                    answer_confidence, agent_module.temp_bucket(question_type, k), self.binning_map), 4)
            else:
                calibrated = round(answer_confidence, 4)
            action = {"act_probability": round(float(act[row, 0]), 4)}

            if q["t"] == "choice":
                keys = list(q["crit"].keys())
                choice = keys[int(probabilities.argmax())]
                answers[qid] = {
                    "type": "choice",
                    "choice": choice,
                    "probabilities": {key: float(value) for key, value in zip(keys, probabilities)},
                    "confidence": round(agent_module.confidence_from_probs(probabilities, k), 4),
                    "answer_confidence": calibrated,
                    "action": action,
                }
            elif q["t"] == "score":
                score = float((agent_module.np.arange(k) * probabilities).sum())
                answers[qid] = {
                    "type": "score",
                    "score": round(score, 4),
                    "legend": {str(index): agent_module.render_criterion(value)
                               for index, value in enumerate(q["crit"])},
                    "probabilities": {str(index): float(value)
                                       for index, value in enumerate(probabilities)},
                    "confidence": round(agent_module.confidence_from_probs(probabilities, k), 4),
                    "answer_confidence": calibrated,
                    "action": action,
                }
            else:
                true_probability = float(probabilities[1])
                answers[qid] = {
                    "type": "noul",
                    "noul": round(true_probability, 4),
                    "confidence": round(max(true_probability, 1.0 - true_probability), 4),
                    "answer_confidence": calibrated,
                    "action": action,
                }
        return answers

    agent._decode_answers = MethodType(decode, agent)


class BatchPredictor:
    def __init__(self, agent, collate, *, batch_size=16, batch_wait_ms=5,
                 alias="fin-laya-mlx-rlcd-2", max_len=2048, head_max_len=1024,
                 slow_request_seconds=30.0):
        self.agent = agent
        self.collate = collate
        self.batch_size = batch_size
        self.batch_wait = batch_wait_ms / 1000.0
        self.alias = alias
        self.max_len = max_len
        self.head_max_len = head_max_len
        self.slow_request_seconds = slow_request_seconds
        self.pending = queue.Queue(maxsize=4096)
        self.completed = self.forward_batches = self.failed = 0
        self.requests = self.slow_requests = 0
        self.max_queue = self.max_forward_seconds = 0.0
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def submit(self, payload, request_id):
        future = Future()
        self.pending.put_nowait((payload, future, request_id, time.monotonic()))
        return future

    def _worker(self):
        while True:
            jobs = [self.pending.get()]
            deadline = time.monotonic() + self.batch_wait
            while len(jobs) < self.batch_size:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    jobs.append(self.pending.get(timeout=remaining))
                except queue.Empty:
                    break
            self._execute(jobs)

    def _execute(self, jobs):
        execute_started = time.monotonic()
        valid = []
        for payload, future, request_id, submitted in jobs:
            if future.cancelled():
                self._record_request(request_id, submitted, execute_started,
                                     None, "cancelled", None)
                continue
            try:
                questions = payload["questions"]
                ids = list(questions)
                if not ids:
                    raise ValueError("questions must not be empty")
                for qid in ids:
                    self.agent._check_question(qid, questions[qid])
                internal = {qid: self.agent._to_internal(questions[qid]) for qid in ids}
                items = self.agent._encode_state(payload["state"], ids, internal,
                                                 max_len=self.max_len,
                                                 head_max_len=self.head_max_len)
                if any(item["state_stats"]["truncated"] for item in items):
                    raise ValueError("truncated persona input rejected")
                valid.append({"payload": payload, "future": future, "ids": ids,
                              "internal": internal, "items": items,
                              "request_id": request_id, "submitted": submitted})
            except Exception as error:
                self.failed += 1
                future.set_exception(error)
                self._record_request(request_id, submitted, execute_started,
                                     None, "error", error)
        if not valid:
            return

        flat = [(job_index, item_index, item)
                for job_index, job in enumerate(valid)
                for item_index, item in enumerate(job["items"])]
        outputs = [None] * len(flat)
        forward_started = time.monotonic()
        try:
            for start in range(0, len(flat), self.batch_size):
                chunk = flat[start:start + self.batch_size]
                batch = self.collate([[entry[2]] for entry in chunk], self.agent.tok.pad_token_id)
                logits, act = self.agent._forward(batch)
                attention = batch["attention_mask"]
                for row, entry in enumerate(chunk):
                    outputs[start + row] = (logits[row:row + 1], act[row:row + 1],
                                            int(attention[row].sum()))
                self.forward_batches += 1
        except Exception as error:
            for job in valid:
                self.failed += 1
                job["future"].set_exception(error)
                self._record_request(job["request_id"], job["submitted"],
                                     execute_started, time.monotonic() - forward_started,
                                     "error", error)
            return
        forward_seconds = time.monotonic() - forward_started
        self.max_forward_seconds = max(self.max_forward_seconds, forward_seconds)

        for job_index, job in enumerate(valid):
            try:
                rows = [outputs[index] for index, entry in enumerate(flat)
                        if entry[0] == job_index]
                logits = __import__("numpy").concatenate([row[0] for row in rows], axis=0)
                act = __import__("numpy").concatenate([row[1] for row in rows], axis=0)
                result = self.agent._decode_answers(logits, act, job["items"],
                                                    job["ids"], job["internal"], 0)
                input_tokens = sum(row[2] for row in rows)
                result = {"model": self.alias, "answers": result,
                          "usage": {"input_tokens": input_tokens, "output_tokens": 0,
                                    "state_tokens": max(item["state_stats"]["state_tokens"]
                                                         for item in job["items"]),
                                    "state_tokens_dropped": 0, "truncated": False,
                                    "truncated_questions": [],
                                    "probability_precision": "float64_softmax_full_precision",
                                    "instruction_truncated": False,
                                    "option_truncated": False,
                                    "complete_input": True}}
                if job["future"].cancelled():
                    self._record_request(job["request_id"], job["submitted"],
                                         execute_started, forward_seconds,
                                         "cancelled", None)
                    continue
                job["future"].set_result(result)
                self.completed += 1
                self._record_request(job["request_id"], job["submitted"],
                                     execute_started, forward_seconds, "ok", None)
            except Exception as error:
                self.failed += 1
                if not job["future"].cancelled():
                    job["future"].set_exception(error)
                self._record_request(job["request_id"], job["submitted"],
                                     execute_started, forward_seconds, "error", error)

    def _record_request(self, request_id, submitted, execute_started,
                        forward_seconds, status, error):
        """Record only slow or failed requests to keep inference logs usable."""
        self.requests += 1
        queue_seconds = max(0.0, execute_started - submitted)
        total_seconds = max(0.0, time.monotonic() - submitted)
        self.max_queue = max(self.max_queue, queue_seconds)
        slow = total_seconds >= self.slow_request_seconds or queue_seconds >= self.slow_request_seconds
        if slow:
            self.slow_requests += 1
        if status == "error" or slow:
            record = {"phase": "request", "request_id": request_id,
                      "status": status, "queue_seconds": round(queue_seconds, 3),
                      "forward_seconds": round(forward_seconds, 3) if forward_seconds is not None else None,
                      "total_seconds": round(total_seconds, 3),
                      "queued": self.pending.qsize()}
            if error is not None:
                record["error"] = type(error).__name__ + ": " + str(error)
            print(json.dumps(record, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--alias", default="fin-laya-mlx-rlcd-2")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--batch-wait-ms", type=float, default=5)
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--head-max-len", type=int, default=1024)
    parser.add_argument("--option-max-tokens", type=int, default=192)
    parser.add_argument("--slow-request-seconds", type=float, default=30.0)
    args = parser.parse_args()

    import os
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_TORCH", "1")
    import torch
    import torch_npu  # noqa: F401
    torch.npu.set_device(args.device)
    torch.backends.mha.set_fastpath_enabled(False)

    import laya.agent as agent_module
    import laya.common as common

    def build(*build_args, **build_kwargs):
        build_kwargs["option_max_tokens"] = args.option_max_tokens
        return complete_build_sequence(common, *build_args, **build_kwargs)

    agent_module.build_sequence = build
    from laya.agent import Agent
    from laya.common import collate_items

    agent = Agent(args.model, device=args.device, fast=False, compile=False)
    limit = agent.model.encoder.config.max_position_embeddings
    if not 4 < args.head_max_len < args.max_len <= limit:
        raise ValueError("invalid context budgets for the shipped encoder")
    agent.cfg.update(max_len=args.max_len, head_max_len=args.head_max_len)
    original_forward = agent._forward

    def forward_fp64(batch):
        with torch.no_grad():
            logits, act = original_forward(batch)
        return logits.astype("float64", copy=False), act.astype("float64", copy=False)

    agent._forward = forward_fp64
    install_full_precision_decoder(agent_module, agent)
    predictor = BatchPredictor(agent, collate_items, batch_size=args.batch_size,
                               batch_wait_ms=args.batch_wait_ms, alias=args.alias,
                               max_len=args.max_len, head_max_len=args.head_max_len,
                               slow_request_seconds=args.slow_request_seconds)
    aliases = {args.alias, "fin-laya-mlx", "fin-laya-mlx-rlcd-2",
               "ya9919/fin-laya-mlx", "laya_rlcd"}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, _format, *values):
            pass

        def send(self, status, value):
            body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except BrokenPipeError:
                # A client can time out while the worker is finishing a valid
                # request.  The inference result is already accounted for.
                pass

        def do_GET(self):
            if self.path not in ("/health", "/healthz", "/models"):
                return self.send(404, {"detail": "unknown endpoint"})
            self.send(200, {"status": "ready", "model": args.alias,
                            "backend": "laya torch_npu FP32",
                            "device": args.device, "max_len": args.max_len,
                            "head_max_len": args.head_max_len,
                            "option_max_tokens": args.option_max_tokens,
                            "batch_size": args.batch_size,
                            "completed": predictor.completed, "failed": predictor.failed,
                            "forward_batches": predictor.forward_batches,
                            "requests": predictor.requests, "slow_requests": predictor.slow_requests,
                            "max_queue_seconds": round(predictor.max_queue, 3),
                            "max_forward_seconds": round(predictor.max_forward_seconds, 3),
                            "queued": predictor.pending.qsize()})

        def do_POST(self):
            if self.path not in ("/predict", "/v1/systemone"):
                return self.send(404, {"detail": "unknown endpoint"})
            try:
                request_id = self.headers.get("X-Request-ID") or uuid.uuid4().hex
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 4 * 1024 ** 2:
                    raise ValueError("invalid request size")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict) or "state" not in payload or "questions" not in payload:
                    raise ValueError("request needs state and questions")
                if payload.get("model", args.alias) not in aliases:
                    raise ValueError("unknown model alias")
                future = predictor.submit(payload, request_id)
                try:
                    result = future.result(timeout=600)
                except FutureTimeoutError:
                    # Remove queued work after the HTTP caller has timed out.
                    # An already-running NPU forward cannot be interrupted,
                    # but its result will no longer occupy a client socket.
                    future.cancel()
                    self.send(504, {"detail": "inference request timed out",
                                    "request_id": request_id})
                    return
                self.send(200, result)
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
                self.send(422, {"detail": str(error)})
            except queue.Full:
                self.send(503, {"detail": "inference queue full; retry"})
            except Exception as error:
                self.send(500, {"detail": type(error).__name__ + ": " + str(error)})

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 1024

    print(json.dumps({"phase": "ready", "port": args.port, "model": args.alias,
                      "device": args.device, "batch_size": args.batch_size,
                      "max_len": args.max_len, "head_max_len": args.head_max_len}),
          flush=True)
    Server((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
