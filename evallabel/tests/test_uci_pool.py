"""The UCI engine pool (evallabel/adapters/uci.py), run against tests/fake_uci_engine.py."""

import os
import re
import sys

from evallabel.adapters.base import Evaluation, Position
from evallabel.adapters.uci import UciEngine, UciPool, position_command, start_engines
from tests.positions import random_positions

FAKE = [sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "fake_uci_engine.py")]
_WL = re.compile(r"\(WL:\s*(-?[0-9.]+)\)")


def search_one(engine: UciEngine, pos: Position) -> Evaluation:
    """One search of the fake engine; its answer is a value that depends on the history it was sent."""
    lines = engine.search(position_command(pos), "go nodes 1")
    wl = float(next(_WL.search(l).group(1) for l in lines if _WL.search(l)))
    return Evaluation(policy=None, wdl=(wl, 0.0, 0.0))


def make_pool(count=1, extra=(), timeout=30.0):
    return UciPool(start_engines(count, FAKE + list(extra), {}, timeout, "fake"), search_one)


def run(pool, positions):
    return pool.collect(pool.submit(positions))


def test_history_reaches_the_engine():
    pool = make_pool()
    try:
        with_history = random_positions(30, seed=7)
        without = random_positions(30, seed=7, with_moves=False)
        a = [ev.wdl[0] for ev in run(pool, with_history)]
        b = [ev.wdl[0] for ev in run(pool, without)]
        assert a != b
    finally:
        pool.close()


def test_two_engines_give_the_same_answers_in_the_same_order():
    positions = random_positions(40, seed=11)
    answers = []
    for n in (1, 2):
        pool = make_pool(n)
        try:
            answers.append([ev.wdl for ev in run(pool, positions)])
        finally:
            pool.close()
    assert answers[0] == answers[1]


def test_engine_that_dies_is_restarted_and_the_position_retried():
    pool = make_pool(extra=["--crash-after", "3"])
    try:
        evals = run(pool, random_positions(20, seed=5))
        assert all(ev.wdl is not None for ev in evals)
        t = pool.timing()
        assert t["restarts"] >= 5 and t["failed_positions"] == 0
    finally:
        pool.close()


def test_engine_that_always_dies_gives_empty_evaluations_not_an_exception():
    pool = make_pool(extra=["--crash-after", "0"], timeout=5)
    try:
        evals = run(pool, random_positions(3, seed=2))
        assert all(ev.policy is None and ev.wdl is None for ev in evals)
        assert pool.timing()["failed_positions"] == 3
    finally:
        pool.close()


def test_engine_that_hangs_is_killed_after_the_timeout():
    pool = make_pool(extra=["--hang-after", "1"], timeout=1.0)
    try:
        evals = run(pool, random_positions(2, seed=4))   # the second search never answers; the restart does
        assert all(ev.wdl is not None for ev in evals)
        assert pool.timing()["restarts"] == 1
    finally:
        pool.close()
