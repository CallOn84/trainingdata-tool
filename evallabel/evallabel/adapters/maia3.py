"""Maia-3 adapter. Uses the official `maia3` package for tokenisation, vocabulary and model loading.

Needs `pip install maia3` (or the CSSLab/maia3 repo on PYTHONPATH) and a CUDA build of torch.
Maia-3 is AGPL-3.0. This file only imports it, so the rest of Stage A stays independent.

Input per position, exactly as maia3/uci.py with `--use-uci-history`:
    8 boards, oldest first, padded at the front by repeating the earliest board.
    Each board is tokenised from its own side to move's point of view (maia3.dataset.tokenize_board),
    giving (64, 12) per board and (64, 96) per position. The model also takes self and opponent Elo.
Output:
    logits_move (4352) masked to legal moves and softmaxed; logits_value (3) = [loss, draw, win].
"""

from __future__ import annotations

import time
from typing import List, Set

import chess
import numpy as np

from ..moves import maia_vocab_index
from ..tokens import board_tokens
from .base import EngineAdapter, Evaluation, Position


class Maia3Adapter(EngineAdapter):
    name = "maia3"

    def __init__(self, model: str = "maia3-79m", device: str | None = None, checkpoint: str | None = None,
                 cache_dir: str | None = None, local_files_only: bool = False, use_amp: bool = True,
                 token_cache_size: int = 60000, precision: str = "amp", compile_model: bool = False,
                 fast_tokens: bool = True, graph: bool = False, graph_batch: int = 256):
        import torch
        from maia3.dataset import tokenize_board
        from maia3.model_registry import resolve_checkpoint_path
        from maia3.uci import load_model, parse_args
        from maia3.utils import get_all_possible_moves, mirror_move

        self._torch = torch
        self._model_alias = model
        self._tokenize = tokenize_board
        self._fast_tokens = fast_tokens   # bitboard version of tokenize_board; selfcheck() compares it with the official one
        self._mirror_move = mirror_move

        argv = ["--model", model]
        if device:
            argv += ["--device", device]
        if checkpoint:
            argv += ["--checkpoint-path", checkpoint]
        if cache_dir:
            argv += ["--cache-dir", cache_dir]
        if local_files_only:
            argv += ["--local-files-only"]
        cfg = parse_args(argv)
        if cfg.checkpoint_path is None:
            cfg.checkpoint_path = resolve_checkpoint_path(
                cfg.model_spec, checkpoint_filename=cfg.checkpoint_filename, cache_dir=cfg.cache_dir,
                revision=cfg.revision, local_files_only=cfg.local_files_only,
                force_download=cfg.force_download, token=cfg.hf_token)
        if cfg.include_time_info:
            raise RuntimeError("this adapter only supports models without time inputs")
        self.cfg = cfg
        self.history = cfg.history
        self.device = cfg.device
        on_cuda = str(cfg.device).startswith("cuda")
        if precision not in ("amp", "fp16", "fp32"):
            raise ValueError("precision must be amp, fp16 or fp32")
        if precision == "fp32":
            use_amp = False
        self.precision = precision
        # fp16 keeps autocast on: some inputs inside the model are float32, and autocast casts them per layer
        self.use_amp = (use_amp or precision == "fp16") and on_cuda and precision != "fp32"
        self.model = load_model(cfg)
        self._on_cuda = on_cuda
        self._check_model_source()
        self._true = torch.ones((), dtype=torch.bool, device=self.device)   # value for the legal-move mask
        self._reference = None
        if precision == "fp16":
            if not on_cuda:
                raise RuntimeError("--precision fp16 needs a CUDA device")
            import copy
            self._reference = copy.deepcopy(self.model)   # float32 copy for the start-up comparison
            self.model = self.model.half()
        self._graph_wanted = bool(graph) and on_cuda   # replay the model as a CUDA graph at a fixed batch size
        self._graph_batch = graph_batch
        self._graph = None
        self._graph_tried = False
        if compile_model:
            try:
                self.model = torch.compile(self.model)
            except Exception as exc:  # compile is optional; keep going without it
                print(f"torch.compile unavailable, running eagerly: {exc}", flush=True)

        moves = get_all_possible_moves()
        self._move_index = {m: i for i, m in enumerate(moves)}
        self._token_cache: dict = {}
        self._token_cache_size = token_cache_size
        self._checked = False
        # prep_s: input assembly and launching the model (no waiting); gpu_wait_s: time spent waiting for the GPU
        # in collect(); post_s: building the policy dicts
        # prep_s is the sum of the parts inside submit(): tok_s (stack and convert the tokens), legal_s (legal moves and
        # vocabulary indices), h2d_s (pinned copies to the GPU), mask_s (legal-move mask), launch_s (model call and
        # softmax, launch only), d2h_s (output copies and event)
        self._t = {"prep_s": 0.0, "tok_s": 0.0, "legal_s": 0.0, "h2d_s": 0.0, "mask_s": 0.0, "launch_s": 0.0,
                   "d2h_s": 0.0, "gpu_wait_s": 0.0, "post_s": 0.0, "batches": 0, "positions": 0, "graph_batches": 0}
        self._warm = {"gpu": 0.0, "batches": 0, "positions": 0}   # batches after the first 8 (compile and cache warm-up)

    def identity(self) -> dict:
        """Model alias and the SHA-256 of the checkpoint file that was loaded (hashed once, about 1 s)."""
        if getattr(self, "_identity", None) is None:
            from ..manifest import file_sha256
            self._identity = {"adapter": self.name, "model": self._model_alias,
                              "checkpoint_sha256": file_sha256(str(self.cfg.checkpoint_path))}
        return self._identity

    def _compare_with_reference(self, tokens32, self_elo, oppo_elo, mask, probs, wdl) -> None:
        """First batch only: compare the fp16 model with a float32 copy and stop on a gross difference."""
        torch = self._torch
        n = min(64, tokens32.shape[0])
        ref_move, ref_value, _ = self._reference(tokens32[:n], self_elo[:n], oppo_elo[:n])
        ref_probs = torch.softmax(ref_move.float().masked_fill(~mask[:n], float("-inf")), dim=-1).nan_to_num(0.0)
        ref_wdl = torch.softmax(ref_value.float(), dim=-1).cpu().numpy()
        policy_diff = float((ref_probs - probs[:n]).abs().max())
        value_diff = float(np.abs(ref_wdl - wdl[:n]).max())
        top1 = float((ref_probs.argmax(-1) == probs[:n].argmax(-1)).float().mean())
        print(f"fp16 check on {n} positions: max policy diff {policy_diff:.4f}, max value diff {value_diff:.4f}, "
              f"top-1 agreement {top1:.3f}", flush=True)
        bad = not np.isfinite(wdl[:n]).all() or policy_diff > 0.05 or value_diff > 0.05 or top1 < 0.95
        self._reference = None   # free the float32 copy
        if bad:
            raise RuntimeError("fp16 output differs too much from float32; run with --precision amp")

    def _check_model_source(self) -> None:
        """maia3/models.py indexes a GPU tensor with a Python list, which makes every forward wait for the GPU."""
        try:
            import inspect
            source = inspect.getsource(type(self.model))
        except Exception:
            return
        if "sq_to[:, rank8_indices, :]" in source:
            print("WARNING: maia3/models.py has `sq_to[:, rank8_indices, :]`. Indexing a GPU tensor with a Python list "
                  "makes every model call wait for the GPU, so batches cannot overlap and throughput drops by about 40%. "
                  "Fix (same result): python -m evallabel.patch_maia3", flush=True)

    def capabilities(self) -> Set[str]:
        return {"policy", "value"}

    def timing(self) -> dict:
        out = dict(self._t)
        w = self._warm
        if w["batches"]:
            out["warm_gpu_wait_ms_per_batch"] = round(1000 * w["gpu"] / w["batches"])
        return out

    # -- input ------------------------------------------------------------------------------

    def _tokens(self, board: chess.Board) -> np.ndarray:
        entry = self._token_cache.get(id(board))
        if entry is not None and entry[0] is board:
            return entry[1]
        if len(self._token_cache) >= self._token_cache_size:
            self._token_cache.clear()
        arr = board_tokens(board) if self._fast_tokens else self._tokenize(board).numpy().astype(np.uint8)
        self._token_cache[id(board)] = (board, arr)  # keeps the board alive, so its id cannot be reused
        return arr

    def _position_tokens(self, history) -> np.ndarray:
        boards = list(history)[-self.history:]
        arrays = [self._tokens(b) for b in boards]
        if len(arrays) < self.history:
            arrays = [arrays[0]] * (self.history - len(arrays)) + arrays
        return np.concatenate(arrays, axis=1)  # (64, 12 * history)

    def selfcheck(self, positions: List[Position]) -> None:
        """Compare our input assembly and move indices with the official maia3 code on real positions."""
        from collections import deque
        from maia3.dataset import get_historical_tokens
        for pos in positions:
            hist = deque((self._tokenize(b) for b in pos.history), maxlen=self.history)
            official = get_historical_tokens(hist, self.cfg, 0.0, 0.0, 0.0, 0.0)[:, :12 * self.history]
            ours = self._torch.from_numpy(self._position_tokens(pos.history).astype(np.float32))
            if not self._torch.equal(official, ours):
                raise AssertionError("token assembly differs from maia3.dataset.get_historical_tokens "
                                     "(rerun with --slow-tokens to use the official tokenizer, and tell me which position: "
                                     + pos.board.fen() + ")")
            white = pos.board.turn == chess.WHITE
            for move in pos.board.legal_moves:
                uci = move.uci()
                official_idx = self._move_index[uci if white else self._mirror_move(uci)]
                if official_idx != maia_vocab_index(white, move):
                    raise AssertionError(f"move index differs from the Maia-3 vocabulary for {uci}")

    # -- inference --------------------------------------------------------------------------

    def _to_device(self, arr: np.ndarray):
        """Copy to the GPU without making the CPU wait for earlier GPU work (pinned memory, non-blocking copy)."""
        t0 = time.perf_counter()
        tensor = self._torch.from_numpy(arr)
        if self._on_cuda:
            out = tensor.pin_memory().to(self.device, non_blocking=True)
        else:
            out = tensor.to(self.device)
        self._t["h2d_s"] += time.perf_counter() - t0
        return out

    # -- CUDA graph -------------------------------------------------------------------------

    def _setup_graph(self, tokens, self_elo, oppo_elo) -> None:
        """Capture the model call at a fixed batch size. Launching the model from Python costs about 70 ms of CPU
        per batch (measured); a graph replay costs about 1 ms. The first batch is run both ways and compared. Any
        failure leaves self._graph unset, and the adapter carries on without a graph."""
        torch = self._torch
        n = tokens.shape[0]
        size = self._graph_batch

        def run(*inputs):
            with torch.autocast(device_type="cuda", enabled=self.use_amp, cache_enabled=False):
                return self.model(*inputs)

        try:
            g_tokens = torch.zeros((size,) + tuple(tokens.shape[1:]), dtype=tokens.dtype, device=self.device)
            g_self = torch.zeros((size,), dtype=self_elo.dtype, device=self.device)
            g_oppo = torch.zeros((size,), dtype=oppo_elo.dtype, device=self.device)
            for static, real in ((g_tokens, tokens), (g_self, self_elo), (g_oppo, oppo_elo)):
                static[:n].copy_(real)
                if n < size:
                    static[n:] = real[:1]   # padding rows hold a real position, so nothing odd runs through the model
            ref_move, ref_value, _ = run(tokens, self_elo, oppo_elo)   # eager reference, also warms up (and compiles)
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    run(g_tokens, g_self, g_oppo)
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = run(g_tokens, g_self, g_oppo)
            graph.replay()
            torch.cuda.synchronize()
            d_move = float((out[0][:n].float() - ref_move.float()).abs().max())
            d_value = float((out[1][:n].float() - ref_value.float()).abs().max())
            print(f"CUDA graph check on {n} positions at batch {size}: max move-logit diff {d_move:.4f}, "
                  f"max value-logit diff {d_value:.4f}", flush=True)
            if not (d_move == d_move and d_value == d_value) or d_move > 0.1 or d_value > 0.05:
                raise RuntimeError("graph output differs from the eager model")
            self._g_tokens, self._g_self, self._g_oppo, self._g_out, self._graph = g_tokens, g_self, g_oppo, out, graph
        except Exception as exc:   # optional speed-up: keep going without it
            self._graph = None
            print(f"CUDA graph unavailable, running eagerly: {type(exc).__name__}: {exc}", flush=True)
            if "rank8" in str(exc) or "capturing" in str(exc):
                print("(an unpatched maia3/models.py also blocks capture: python -m evallabel.patch_maia3)", flush=True)

    def _replay(self, tokens, self_elo, oppo_elo):
        n = tokens.shape[0]
        self._g_tokens[:n].copy_(tokens, non_blocking=True)
        self._g_self[:n].copy_(self_elo, non_blocking=True)
        self._g_oppo[:n].copy_(oppo_elo, non_blocking=True)
        self._graph.replay()
        return self._g_out[0][:n], self._g_out[1][:n]

    def evaluate(self, batch: List[Position]) -> List[Evaluation]:
        return self.collect(self.submit(batch))

    def submit(self, batch: List[Position]):
        """Assemble the input and start the model. Returns without waiting for the GPU."""
        torch = self._torch
        if not batch:
            return [], None, None, None, 0
        if not self._checked:  # first call: compare our input assembly with the official code
            sample = batch[::max(1, len(batch) // 24) | 1][:24]   # positions spread over the batch, both colours
            self.selfcheck(sample)
            print(f"input check passed on {len(sample)} positions ({'bitboard' if self._fast_tokens else 'official'} tokens)", flush=True)
            self._checked = True
        t0 = time.perf_counter()
        stacked = np.stack([self._position_tokens(p.history) for p in batch]).astype(np.float32)
        self._t["tok_s"] += time.perf_counter() - t0
        tokens = self._to_device(stacked)
        tokens32 = tokens
        self_elo = self._to_device(np.array([p.self_elo for p in batch], dtype=np.int64))
        oppo_elo = self._to_device(np.array([p.oppo_elo for p in batch], dtype=np.int64))

        t_leg = time.perf_counter()
        legal: List[List[chess.Move]] = []
        rows: List[int] = []
        cols: List[int] = []
        for row, pos in enumerate(batch):
            white = pos.board.turn == chess.WHITE
            moves = list(pos.board.legal_moves)
            legal.append(moves)
            rows.extend([row] * len(moves))
            cols.extend(maia_vocab_index(white, m) for m in moves)
        self._t["legal_s"] += time.perf_counter() - t_leg
        rows_t = self._to_device(np.array(rows, dtype=np.int64))
        cols_t = self._to_device(np.array(cols, dtype=np.int64))
        t_mask = time.perf_counter()
        mask = torch.zeros((len(batch), len(self._move_index)), dtype=torch.bool, device=self.device)
        mask.index_put_((rows_t, cols_t), self._true)   # `mask[rows_t, cols_t] = True` would wait for the GPU
        t_launch = time.perf_counter()
        self._t["mask_s"] += t_launch - t_mask

        with torch.no_grad():
            if self._graph_wanted and not self._graph_tried and len(batch) <= self._graph_batch:
                self._graph_tried = True
                self._setup_graph(tokens, self_elo, oppo_elo)
            if self._graph is not None and len(batch) <= self._graph_batch:
                logits_move, logits_value = self._replay(tokens, self_elo, oppo_elo)
                self._t["graph_batches"] += 1
            else:
                with torch.autocast(device_type="cuda", enabled=self.use_amp):
                    logits_move, logits_value, _ = self.model(tokens, self_elo, oppo_elo)
            logits_move = logits_move.float().masked_fill(~mask, float("-inf"))
            # An empty legal-move row would be all -inf, so give it a zero row instead of NaNs.
            probs = torch.softmax(logits_move, dim=-1).nan_to_num(0.0)
            flat_d = probs[rows_t, cols_t]   # legal-move probabilities only
            wdl_d = torch.softmax(logits_value.float(), dim=-1)   # [loss, draw, win]
            if self._reference is not None:   # first fp16 batch only; this waits for the GPU once
                self._compare_with_reference(tokens32, self_elo, oppo_elo, mask, probs, wdl_d.cpu().numpy())
        t_d2h = time.perf_counter()
        self._t["launch_s"] += t_d2h - t_launch
        if self._on_cuda:
            flat_h = torch.empty(flat_d.shape, dtype=flat_d.dtype, pin_memory=True)
            wdl_h = torch.empty(wdl_d.shape, dtype=wdl_d.dtype, pin_memory=True)
            flat_h.copy_(flat_d, non_blocking=True)
            wdl_h.copy_(wdl_d, non_blocking=True)
            event = torch.cuda.Event()
            event.record()
        else:
            flat_h, wdl_h, event = flat_d, wdl_d, None
        t_end = time.perf_counter()
        self._t["d2h_s"] += t_end - t_d2h
        self._t["prep_s"] += t_end - t0
        return legal, flat_h, wdl_h, event, len(batch)

    def collect(self, handle) -> List[Evaluation]:
        """Wait for a submitted batch and build its evaluations."""
        legal, flat_h, wdl_h, event, n_batch = handle
        if not n_batch:
            return []
        t0 = time.perf_counter()
        if event is not None:
            event.synchronize()
        flat = flat_h.numpy()
        wdl = wdl_h.numpy()
        t1 = time.perf_counter()
        out = []
        start = 0
        for row, moves in enumerate(legal):
            n = len(moves)
            policy = dict(zip(moves, flat[start:start + n].tolist())) if n else None
            start += n
            lose, draw, win = (float(x) for x in wdl[row])
            out.append(Evaluation(policy=policy, wdl=(win, draw, lose)))
        t2 = time.perf_counter()
        self._t["gpu_wait_s"] += t1 - t0
        self._t["post_s"] += t2 - t1
        self._t["batches"] += 1
        self._t["positions"] += n_batch
        if self._t["batches"] > 8:
            self._warm["gpu"] += t1 - t0
            self._warm["batches"] += 1
            self._warm["positions"] += n_batch
        return out
