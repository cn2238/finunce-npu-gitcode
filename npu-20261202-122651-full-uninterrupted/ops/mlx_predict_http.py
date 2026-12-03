"""Thin MAS /predict transport for the existing laya_mlx.Agent CUDA runtime.

No alternative encoder, heads, calibration or answer decoder is introduced. Requests
are prepared by Agent.prepare, collated with upstream collate_items, forwarded once,
and decoded by the original Agent.predict against its own portion of that forward.
One inference thread owns the Agent. Complete prefix rendering rejects oversized
inputs rather than silently applying upstream's 48-token option slice.
"""
import argparse
from concurrent.futures import Future
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import queue
import threading
import time


def install_high_precision_softmax(agent_module):
    """Decode FP16 logits in float64 and serialize their unrounded probabilities.

    Upstream rounds each probability to four decimal places, which can make a
    valid softmax add to 0.9999/1.0001. This transport computes the same calibrated
    softmax from raw logits, never from rounded response probabilities.
    """
    np = agent_module.np
    class Float64DecoderNumpy:
        def __getattr__(self, name):
            return getattr(np, name)
        def asarray(self, value, *args, **kwargs):
            if not args and 'dtype' not in kwargs:
                kwargs['dtype'] = np.float64
            return np.asarray(value, *args, **kwargs)
    # Original Agent.predict's np.asarray(logits)/np.asarray(act) now casts before
    # its original temperature, exponentiation, sum, confidence and choice logic.
    agent_module.np = Float64DecoderNumpy()

    def write_probabilities(agent, result, outputs, items, question_ids):
        for question_id, item, (logits, _act) in zip(question_ids, items, outputs):
            answer = result['answers'][question_id]
            if 'probabilities' not in answer:
                continue
            labels = list(answer['probabilities'])
            k, question_type = len(item['markers']), item['qtype']
            if len(labels) != k:
                raise ValueError('probability labels differ from option markers')
            temperature = agent.temperature_by_options.get(
                agent_module.temp_bucket(question_type, k), agent.temperature[question_type])
            z = np.asarray(logits, dtype=np.float64)[0, :k] / float(temperature)
            probabilities = np.exp(z - z.max())
            probabilities /= probabilities.sum(dtype=np.float64)
            if not np.isfinite(probabilities).all():
                raise FloatingPointError('non-finite float64 choice probabilities')
            if answer['type'] == 'choice' and answer['choice'] != labels[int(probabilities.argmax())]:
                raise ValueError('float64 probability argmax differs from decoded choice')
            answer['probabilities'] = {label: float(value)
                                       for label, value in zip(labels, probabilities)}
        result['usage']['probability_precision'] = 'float64_softmax_full_precision'
    return write_probabilities


def install_complete_rendering(agent_module, common, *, option_max_tokens):
    """Use the upstream layout and markers with complete instructions/options."""
    def build_sequence(tok, state, q, max_len=512, head_max_len=192,
                       option_order=None, truncate_left=False, state_ids=None,
                       return_stats=False, return_truncation_stats=False,
                       return_layout=False):
        options = common.render_options(q)
        order = option_order if option_order is not None else list(range(len(options)))
        instruction = str(q['ins']).replace(tok.mask_token, ' ')
        head = tok('%s question: %s' % (q['t'], instruction),
                   add_special_tokens=False)['input_ids']
        option_ids = []
        for index in order:
            values = tok(' ' + options[index].replace(tok.mask_token, ' '),
                         add_special_tokens=False)['input_ids']
            if len(values) > option_max_tokens:
                raise ValueError('complete option exceeds option_max_tokens: %d > %d'
                                 % (len(values), option_max_tokens))
            option_ids.append([tok.mask_token_id] + values)
        if len(head) + sum(map(len, option_ids)) > head_max_len:
            raise ValueError('complete instructions/options exceed head_max_len: %d > %d'
                             % (len(head) + sum(map(len, option_ids)), head_max_len))
        prefix = [tok.cls_token_id] + head + [tok.sep_token_id]
        markers = []
        for values in option_ids:
            markers.append(len(prefix))
            prefix.extend(values)
        prefix.append(tok.sep_token_id)
        if state_ids is None:
            state_ids = tok(common.serialize_state(state).replace(tok.mask_token, ' '),
                            add_special_tokens=False)['input_ids']
        if len(prefix) + len(state_ids) + 1 > max_len:
            raise ValueError('complete persona/question input exceeds max_len: %d > %d'
                             % (len(prefix) + len(state_ids) + 1, max_len))
        ids, kept_markers, state_stats = common.finish_sequence(
            tok, prefix, markers, state_ids, max_len, truncate_left)
        if state_stats['truncated'] or kept_markers != markers:
            raise ValueError('complete input unexpectedly truncated')
        result = (ids, kept_markers)
        if return_stats:
            result += ({'options': len(option_ids),
                        'options_distinct': len({tuple(values) for values in option_ids}),
                        'tokens_per_option': None},)
        if return_truncation_stats:
            result += (state_stats,)
        if return_layout:
            result += (common.parallel_layout(markers, len(prefix), len(ids)),)
        return result
    agent_module.build_sequence = build_sequence


class BatchPredictor:
    """Batch only the upstream forward; preserve each request's public decoder."""
    def __init__(self, agent, collate, *, batch_size=32, batch_wait_ms=5,
                 alias='fin-laya-mlx-rlcd-2', cache_clear=None,
                 probability_writer=None):
        self.agent, self.collate = agent, collate
        self.batch_size, self.batch_wait = batch_size, batch_wait_ms / 1000
        self.alias, self.cache_clear = alias, cache_clear
        self.probability_writer = probability_writer
        self.pending = queue.Queue(maxsize=4096)
        self.completed = self.forward_batches = self.failed = 0
        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

    def submit(self, payload):
        future = Future()
        self.pending.put_nowait((payload, future))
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
        valid = []
        for payload, future in jobs:
            try:
                items, internal = self.agent.prepare(payload['state'], payload['questions'])
                if not items:
                    raise ValueError('questions must not be empty')
                if any(item['state_stats']['truncated'] for item in items):
                    raise ValueError('truncated persona input rejected')
                valid.append((payload, future, items, internal))
            except Exception as error:
                self.failed += 1
                future.set_exception(error)
        if not valid:
            return
        original_prepare, original_forward = self.agent.prepare, self.agent.forward
        try:
            flat = [item for _, _, items, _ in valid for item in items]
            # More than one question per request still respects the same GPU cap.
            outputs = []
            for start in range(0, len(flat), self.batch_size):
                chunk = flat[start:start + self.batch_size]
                batch = self.collate(chunk, self.agent.tok.pad_token_id,
                                     pad_to_multiple=self.agent.pad_to_multiple,
                                     max_length=self.agent.cfg['max_len'])
                logits, act = original_forward(batch)
                outputs.extend((logits[index:index + 1], act[index:index + 1])
                               for index in range(len(chunk)))
                self.forward_batches += 1
            cursor = 0
            for payload, future, items, internal in valid:
                try:
                    own_outputs = outputs[cursor:cursor + len(items)]
                    cursor += len(items)
                    self.agent.prepare = lambda _state, _questions: (items, internal)
                    # Decoder batch size one avoids a second matrix concatenation;
                    # all requests' GPU work has already occurred above.
                    decoder_cursor = 0
                    def cached_forward(_batch):
                        nonlocal decoder_cursor
                        result = own_outputs[decoder_cursor]
                        decoder_cursor += 1
                        return result
                    self.agent.forward = cached_forward
                    old_batch_size = self.agent.batch_size
                    self.agent.batch_size = 1
                    try:
                        result = self.agent.predict(
                            payload['state'], payload['questions'],
                            min_confidence=payload.get('min_confidence'))
                    finally:
                        self.agent.batch_size = old_batch_size
                    if self.probability_writer is not None:
                        self.probability_writer(self.agent, result, own_outputs,
                                                items, list(payload['questions']))
                    if result['usage']['truncated'] or result['usage'].get('options'):
                        raise ValueError('truncated input or collapsed options rejected')
                    result['model'] = self.alias
                    result['usage'].update(instruction_truncated=False,
                                           option_truncated=False,
                                           complete_input=True)
                    future.set_result(result)
                    self.completed += 1
                except Exception as error:
                    self.failed += 1
                    future.set_exception(error)
        except Exception as error:
            for _, future, _, _ in valid:
                if not future.done():
                    self.failed += 1
                    future.set_exception(error)
        finally:
            self.agent.prepare, self.agent.forward = original_prepare, original_forward
        if self.cache_clear and self.forward_batches % 256 == 0:
            self.cache_clear()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--alias', default='fin-laya-mlx-rlcd-2')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--batch-wait-ms', type=float, default=5)
    parser.add_argument('--max-len', type=int, default=2048)
    parser.add_argument('--head-max-len', type=int, default=1024)
    parser.add_argument('--option-max-tokens', type=int, default=192)
    args = parser.parse_args()
    import mlx.core as mx
    import laya_mlx.agent as agent_module
    import laya_mlx.common as common
    if not mx.cuda.is_available():
        raise RuntimeError('MLX CUDA unavailable')
    mx.set_cache_limit(2 * 1024 ** 3)
    agent = agent_module.Agent(args.model, dtype='float16', device='gpu',
                              compile=False, cache_prompts=False,
                              batch_size=args.batch_size)
    limit = agent.encoder_cfg['max_position_embeddings']
    if not 4 < args.head_max_len < args.max_len <= limit:
        raise ValueError('invalid context budgets for the shipped encoder')
    agent.cfg.update(max_len=args.max_len, head_max_len=args.head_max_len)
    install_complete_rendering(agent_module, common,
                               option_max_tokens=args.option_max_tokens)
    probability_writer = install_high_precision_softmax(agent_module)
    predictor = BatchPredictor(agent, agent_module.collate_items,
                               batch_size=args.batch_size,
                               batch_wait_ms=args.batch_wait_ms, alias=args.alias,
                               # The runtime already bounds its allocator cache.
                               # An uncaught periodic clear can kill the only
                               # inference worker while HTTP remains available.
                               cache_clear=None,
                               probability_writer=probability_writer)
    aliases = {args.alias, 'fin-laya-mlx', 'fin-laya-mlx-rlcd-2',
               'ya9919/fin-laya-mlx', 'laya_rlcd'}
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        def log_message(self, _format, *values):
            pass
        def send(self, status, value):
            body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            if self.path not in ('/health', '/healthz', '/models'):
                return self.send(404, {'detail': 'unknown endpoint'})
            self.send(200, {'status': 'ready', 'model': args.alias,
                           'backend': 'laya_mlx CUDA FP16',
                           'max_len': args.max_len, 'head_max_len': args.head_max_len,
                           'option_max_tokens': args.option_max_tokens,
                           'batch_size': args.batch_size,
                           'completed': predictor.completed, 'failed': predictor.failed,
                           'forward_batches': predictor.forward_batches,
                           'queued': predictor.pending.qsize()})
        def do_POST(self):
            if self.path not in ('/predict', '/v1/systemone'):
                return self.send(404, {'detail': 'unknown endpoint'})
            try:
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 4 * 1024 ** 2:
                    raise ValueError('invalid request size')
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict) or 'state' not in payload or 'questions' not in payload:
                    raise ValueError('request needs state and questions')
                if payload.get('model', args.alias) not in aliases:
                    raise ValueError('unknown model alias')
                result = predictor.submit(payload).result(timeout=600)
                self.send(200, result)
            except (ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
                self.send(422, {'detail': str(error)})
            except queue.Full:
                self.send(503, {'detail': 'inference queue full; retry'})
            except Exception as error:
                self.send(500, {'detail': type(error).__name__ + ': ' + str(error)})
    class Server(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 1024
    print(json.dumps({'phase': 'ready', 'port': args.port, 'model': args.alias,
                      'batch_size': args.batch_size, 'max_len': args.max_len,
                      'head_max_len': args.head_max_len}), flush=True)
    Server((args.host, args.port), Handler).serve_forever()


if __name__ == '__main__':
    main()
