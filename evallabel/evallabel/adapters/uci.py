"""UCI engine processes and a pool of them that answers batches of positions.

`UciEngine` is one child process speaking UCI. `UciPool` owns several of them, one worker thread each, and exposes
the submit/collect split the driver uses to overlap engine work with its own. The adapters (lc0.py, stockfish.py)
only say what to send and how to read the answer.

Two kinds of failure, handled differently:

* `EngineError`: the process died, hung past the timeout, or closed its pipe. The pool restarts that engine and
  retries the position once; a second failure gives an empty `Evaluation` (the position then takes the tool's
  fallback labels) and is counted.
* `EngineOutputError`: the engine answered, but not in the shape the adapter relies on (a move missing, an option
  the engine does not have). That means a wrong engine version or settings, not bad luck, so it is never retried
  and stops the run.
"""

from __future__ import annotations

import collections
import os
import queue
import subprocess
import threading
import time
from concurrent.futures import Future
from typing import Callable, Deque, Dict, List, Optional, Sequence

from .base import Evaluation, Position


class EngineError(RuntimeError):
    """The engine process failed (exit, hang, broken pipe). Retried after a restart."""


class EngineOutputError(RuntimeError):
    """The engine's output does not match what the adapter expects. Not retried."""


def position_parts(pos: Position):
    """(start FEN, move list as UCI strings): the oldest board of the history and the moves from it to the position.

    Without the move list (a Position built by hand) it is the position itself and no moves.
    """
    history = pos.history
    if pos.moves and history and len(pos.moves) == len(history) - 1:
        return history[0].fen(), [m.uci() for m in pos.moves]
    return pos.board.fen(), []


def position_command(pos: Position) -> str:
    """`position fen <oldest board> moves ...`, so the engine sees the same history the driver holds."""
    fen, moves = position_parts(pos)
    return "position fen " + fen + (" moves " + " ".join(moves) if moves else "")


class UciEngine:
    """One engine process. Used by one thread at a time."""

    def __init__(self, command: Sequence[str], options: Dict[str, str], timeout: float = 120.0, label: str = "engine",
                 env: Optional[Dict[str, str]] = None):
        self.command = list(command)
        self.options = dict(options)
        self.env = dict(env) if env else None      # added to this process's environment for the child
        self.timeout = timeout
        self.label = label
        self.id_name = ""
        self.option_names: List[str] = []
        self._proc: Optional[subprocess.Popen] = None
        self._stderr_tail: Deque[str] = collections.deque(maxlen=40)
        self._deadline: Optional[float] = None
        self._start()

    # -- process ----------------------------------------------------------------------------------------------

    def _start(self) -> None:
        try:
            proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1,
                                    env={**os.environ, **self.env} if self.env else None)
        except OSError as exc:
            raise EngineOutputError(f"cannot start {self.command[0]!r}: {exc}") from exc
        self._proc = proc
        self._stderr_tail.clear()
        threading.Thread(target=self._drain_stderr, args=(proc,), daemon=True).start()
        threading.Thread(target=self._watch, args=(proc,), daemon=True).start()
        self._send("uci")
        lines = self._read_until("uciok")
        self.option_names = []
        for line in lines:
            if line.startswith("id name "):
                self.id_name = line[len("id name "):].strip()
            elif line.startswith("option name "):
                rest = line[len("option name "):]
                self.option_names.append(rest.split(" type ", 1)[0].strip())
        known = {n.lower() for n in self.option_names}
        for name, value in self.options.items():
            if name.lower() not in known:
                self.close()
                raise EngineOutputError(f"{self.id_name or self.command[0]} has no UCI option {name!r}; "
                                        f"this adapter needs an engine version that has it")
            self._send(f"setoption name {name} value {value}")
        self._send("isready")
        self._read_until("readyok")

    def _drain_stderr(self, proc: subprocess.Popen) -> None:
        try:
            for line in proc.stderr:
                self._stderr_tail.append(line.rstrip())
        except (ValueError, OSError):
            pass

    def _watch(self, proc: subprocess.Popen) -> None:
        """Kill a process that has not answered by its deadline, which turns the blocked read into an EngineError."""
        while proc.poll() is None:
            time.sleep(0.5)
            deadline = self._deadline
            if deadline is not None and proc is self._proc and time.monotonic() > deadline:
                proc.kill()
                return

    def _send(self, text: str) -> None:
        try:
            self._proc.stdin.write(text + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            raise EngineError(f"{self.label}: cannot write to the engine ({exc}){self._tail()}") from exc

    def _tail(self) -> str:
        return ("; last stderr: " + " | ".join(list(self._stderr_tail)[-5:])) if self._stderr_tail else ""

    def _read_until(self, prefix: str) -> List[str]:
        """Read lines up to and including the first one that starts with `prefix`."""
        out: List[str] = []
        self._deadline = time.monotonic() + self.timeout
        try:
            readline = self._proc.stdout.readline
            while True:
                line = readline()
                if not line:
                    raise EngineError(f"{self.label}: engine closed its output while waiting for {prefix!r} "
                                      f"(exit code {self._proc.poll()}){self._tail()}")
                line = line.rstrip("\r\n")
                out.append(line)
                if line.startswith(prefix):
                    return out
        finally:
            self._deadline = None

    # -- use --------------------------------------------------------------------------------------------------

    def search(self, position: str, go: str, fresh: bool = True, before: Sequence[str] = ()) -> List[str]:
        """Run one search and return every output line up to `bestmove`.

        With `fresh` the engine is told `ucinewgame` first, which clears its tree, hash and history so the answer
        does not depend on which positions it saw before (needed for repeatable labels and for resuming).
        `before` is a list of other commands sent first, for an engine that is reset some other way.
        """
        if fresh:
            self._send("ucinewgame")
        for command in before:
            self._send(command)
        self._send(position)
        self._send(go)
        return self._read_until("bestmove")

    def restart(self) -> None:
        self.close()
        self._start()

    def close(self) -> None:
        proc = self._proc
        if proc is None:
            return
        self._proc = None
        try:
            if proc.poll() is None:
                try:
                    proc.stdin.write("quit\n")
                    proc.stdin.flush()
                except (BrokenPipeError, OSError, ValueError):
                    pass
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        finally:
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass


class UciPool:
    """Several engines, each with its own thread. `one(engine, position)` answers a single position."""

    def __init__(self, engines: List[UciEngine], one: Callable[[UciEngine, Position], Evaluation]):
        self.engines = engines
        self._one = one
        self._queues: List["queue.Queue"] = [queue.Queue() for _ in engines]
        self.restarts = [0] * len(engines)
        self.failures = [0] * len(engines)
        self.search_s = [0.0] * len(engines)
        self.positions = [0] * len(engines)
        self._threads = [threading.Thread(target=self._loop, args=(i,), daemon=True, name=f"uci-{i}")
                         for i in range(len(engines))]
        for t in self._threads:
            t.start()

    def submit(self, batch: List[Position]) -> List[Future]:
        """Split the batch into one contiguous slice per engine and queue the slices."""
        n = len(self.engines)
        size = -(-len(batch) // n) if batch else 0
        futures: List[Future] = []
        for i in range(n):
            part = batch[i * size:(i + 1) * size]
            if part:
                fut: Future = Future()
                self._queues[i].put((part, fut))
                futures.append(fut)
        return futures

    def collect(self, handle: List[Future]) -> List[Evaluation]:
        out: List[Evaluation] = []
        for fut in handle:
            out.extend(fut.result())
        return out

    def _loop(self, i: int) -> None:
        q = self._queues[i]
        while True:
            item = q.get()
            if item is None:
                return
            part, fut = item
            try:
                fut.set_result([self._run(i, pos) for pos in part])
            except BaseException as exc:  # includes EngineOutputError: the run must see it
                fut.set_exception(exc)

    def _run(self, i: int, pos: Position) -> Evaluation:
        engine = self.engines[i]
        t0 = time.perf_counter()
        try:
            for attempt in (0, 1):
                try:
                    result = self._one(engine, pos)
                    break
                except EngineError:
                    if attempt == 1:
                        self.failures[i] += 1
                        result = Evaluation()
                        break
                    self.restarts[i] += 1
                    engine.restart()
        finally:
            self.search_s[i] += time.perf_counter() - t0
        self.positions[i] += 1
        return result

    def timing(self) -> dict:
        return {"engines": len(self.engines), "engine_busy_s": round(sum(self.search_s), 1),
                "positions": sum(self.positions), "restarts": sum(self.restarts), "failed_positions": sum(self.failures)}

    def close(self) -> None:
        for q in self._queues:
            q.put(None)
        for t in self._threads:
            t.join(timeout=10)
        for engine in self.engines:
            engine.close()


def start_engines(count: int, command: Sequence[str], options: Dict[str, str], timeout: float, label: str,
                  env: Optional[Dict[str, str]] = None) -> List[UciEngine]:
    engines: List[UciEngine] = []
    try:
        for k in range(count):
            engines.append(UciEngine(command, options, timeout=timeout, label=f"{label} #{k}", env=env))
    except BaseException:
        for e in engines:
            e.close()
        raise
    return engines
