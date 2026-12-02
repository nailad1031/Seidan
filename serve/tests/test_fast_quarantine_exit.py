"""The launcher's side of an engine that ends itself after a fast prefill call without a drain proof (CPU only).

The engine answers that request with an ERR line and ends with exit code 3 without its teardown.  These tests check
that both of the engine's texts for it are recognized by the launcher's two ERR checks, and that exit code 3 is held to
the unusable-restart cap and to engine_restart_on_unusable (and the one degraded restart of fast_prefill_safe_mode).

Run from the repository root:  python -B -m unittest discover -s serve/tests
"""
from __future__ import annotations

import io
import queue
import re
import subprocess
import sys
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import serve.server as srv  # noqa: E402


def _cxx_literal(rel: str, name: str) -> str:
    """The value of `inline constexpr const char* <name> = "..." "...";` in a C++ header (adjacent literals joined)."""
    text = (ROOT / rel).read_text(encoding="utf-8")
    m = re.search(r"\b" + re.escape(name) + r"\s*=\s*((?:\"(?:[^\"\\]|\\.)*\"\s*)+);", text)
    if not m:
        raise AssertionError(f"{name} not found in {rel}")
    parts = re.findall(r"\"((?:[^\"\\]|\\.)*)\"", m.group(1))
    return "".join(parts).encode("ascii").decode("unicode_escape")


def _err_text(line: str) -> str:
    """What the launcher takes from an ERR line (as _generate does)."""
    assert line.startswith("ERR")
    return line[4:].strip()


class QuarantineTextTests(unittest.TestCase):
    """Both quarantine texts reach the launcher's 'can no longer serve' and 'made so by the fast prefill' checks."""

    def setUp(self):
        self.fixed_line = _cxx_literal("src/glm/serve_fast_prefill.hpp", "kServeQuarantineErrLine")
        self.gate_text = _cxx_literal("include/strata/glm/fast_call_guard.hpp", "kFastQuarantinedError")

    def _both(self, text):
        return bool(srv._ENGINE_UNUSABLE.search(text)), bool(srv._FAST_PREFILL_UNUSABLE.search(text))

    def test_fixed_err_line(self):
        self.assertTrue(self.fixed_line.startswith("ERR ") and self.fixed_line.endswith("\n"))
        self.assertEqual(self.fixed_line.count("\n"), 1)
        self.assertEqual(self._both(_err_text(self.fixed_line)), (True, True), self.fixed_line)

    def test_gate_error(self):
        self.assertNotIn("\n", self.gate_text)
        self.assertEqual(self._both(self.gate_text), (True, True), self.gate_text)
        # the serve's request loop prints an exception's text as "ERR <text>"
        self.assertEqual(self._both(_err_text("ERR " + self.gate_text + "\n")), (True, True))

    def test_the_other_quarantine_texts_still_match(self):
        for text in ("fast prefill: the DLL returned without a drain proof; the engine is quarantined",
                     "glm engine: unusable after an earlier engine failure (fast prefill: no drain proof)"):
            self.assertEqual(self._both(text), (True, True), text)

    def test_the_old_texts_did_not(self):
        # why the texts changed: neither check recognized these
        for text in ("fast_prefill_quarantined",
                     "glm engine: refused after a fast prefill call without a drain proof (the process must end "
                     "without the usual teardown)"):
            self.assertEqual(self._both(text), (False, False), text)

    def test_a_plain_request_error_is_not_unusable(self):
        self.assertEqual(self._both("expected GEN"), (False, False))


class _Proc:
    """A process stand-in: its exit code (None: running), kill / wait as Popen's."""

    def __init__(self, code=None):
        self.code = code
        self.killed = 0
        self.stdin = io.StringIO()

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        if self.code is None:
            raise subprocess.TimeoutExpired("engine", timeout)
        return self.code

    def kill(self):
        self.killed += 1


class _Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


_FAST_ARGS = ["--native", "pack", "--fast-prefill-dll", "fp.dll", "--fast-prefill-report-dir", "r"]


def _engine(code=3, *, restart_on_unusable=True, cap=3, safe_mode=False, args=None):
    """A StrataEngine without a process: its old process ended with `code`; restart() records each start."""
    eng = srv.StrataEngine.__new__(srv.StrataEngine)
    eng.proc = _Proc(code)
    eng.ended = code is not None
    eng.unusable = None
    eng.log = subprocess.DEVNULL
    eng.log_path = None
    eng.info = {"fast_prefill": 1}
    eng.max_context, eng.can_stop, eng.ready_timed_out = 4096, True, False
    eng.prefix_diag = None
    eng.report_dir, eng.report_keep = None, None
    eng.restart_on_unusable = restart_on_unusable
    eng.unusable_restart_max = cap
    eng.clock = _Clock()
    eng._clock = eng.clock
    args = list(_FAST_ARGS if args is None else args)
    eng.spawn = ("seidan-serve.exe", args, None, None, None)
    eng.spawn_configured = eng.spawn
    eng._safe_mode_strikes = []
    eng._safe_mode_degraded = False
    eng._safe_mode_kind = None
    eng._safe_mode_degraded_at_unix = None
    eng._safe_mode_removed_args = 0
    eng._safe_mode_state = None
    eng.fast_prefill_safe_mode = safe_mode
    eng.fast_prefill_safe_mode_strikes = 2
    eng.starts = []

    def fake_init(exe, a, cwd, log, env):             # the new process: running, ready
        eng.starts.append(list(a))
        eng.proc = _Proc(None)
        eng.ended = False
        eng.unusable = None
        eng.max_context = 4096
        eng.info = {}
    eng.__dict__["__init__"] = fake_init
    return eng


def _restart(eng):
    with redirect_stdout(io.StringIO()) as out:
        eng.restart()
    return out.getvalue()


def _self_end(eng, code=3):
    """The running engine ends itself again (no ERR seen by the launcher)."""
    eng.proc = _Proc(code)
    eng.ended = True


class SelfExitRestartTests(unittest.TestCase):
    def test_under_the_cap_it_starts_again_and_counts(self):
        eng = _engine()
        out = _restart(eng)
        self.assertEqual(len(eng.starts), 1)
        self.assertEqual(len(eng.unusable_restarts), 1)
        self.assertIn("ended itself (exit code 3", out)
        self.assertIn("it is started again", out)

    def test_at_the_cap_it_is_not_started_again(self):
        eng = _engine(cap=3)
        for _ in range(3):
            _restart(eng)
            _self_end(eng)
        self.assertEqual(len(eng.starts), 3)
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(srv.EngineUnusable) as cm:
                eng.restart()
        self.assertEqual(len(eng.starts), 3, "no fourth start")
        self.assertEqual(eng.proc.killed, 0, "nothing else was done")
        msg = str(cm.exception)
        self.assertIn("not started again automatically", msg)
        self.assertIn("Unload and Load", msg)
        self.assertEqual(srv._classify_err_code(cm.exception, "engine"), "engine_unusable_capped")
        state = eng.unusable_state()
        self.assertTrue(state["capped"] and state["currently_unusable"])
        self.assertFalse(eng.alive())
        # every later request gets the same answer while the window holds
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(srv.EngineUnusable):
                eng.restart()
        self.assertEqual(len(eng.starts), 3)
        self.assertEqual(len(eng.unusable_restarts), 3, "a held exit is not counted")
        # the window lets it start again
        eng.clock.t += eng.unusable_restart_window_s + 1
        _restart(eng)
        self.assertEqual(len(eng.starts), 4)
        self.assertFalse(eng.unusable_state()["currently_unusable"])

    def test_cap_zero(self):
        eng = _engine(cap=0)
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(srv.EngineUnusable):
                eng.restart()
        self.assertEqual(eng.starts, [])

    def test_restart_on_unusable_false(self):
        eng = _engine(restart_on_unusable=False)
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(srv.EngineUnusable) as cm:
                eng.restart()
        self.assertEqual(eng.starts, [])
        self.assertIn("engine_restart_on_unusable is false", str(cm.exception))
        self.assertIn("not started again automatically", str(cm.exception))
        eng.clock.t += 10 * eng.unusable_restart_window_s     # not a window: held until Unload / Load
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(srv.EngineUnusable):
                eng.restart()
        self.assertEqual(eng.starts, [])

    def test_other_exit_codes_unchanged(self):
        for code in (0, 1, 2, -9, 137, None):
            eng = _engine(code, restart_on_unusable=False, cap=0)
            if code is None:
                eng.ended = True                       # output closed, the OS not done yet: waited once
                eng.proc.wait = lambda timeout=None: 1
            _restart(eng)
            self.assertEqual(len(eng.starts), 1, f"exit code {code}: the restart as before")
            self.assertFalse(getattr(eng, "unusable_restarts", []), f"exit code {code}: not counted")

    def test_popen_failure_does_not_recount_same_self_exit(self):
        eng = _engine(cap=3)
        eng.unusable_restarts = [eng.clock.t - 20, eng.clock.t - 10]
        old_proc = eng.proc
        calls = {"n": 0}
        orig_init = eng.__dict__["__init__"]

        def flaky_init(exe, a, cwd, log, env):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError("simulated Popen failure before process spawn")
            return orig_init(exe, a, cwd, log, env)

        eng.__dict__["__init__"] = flaky_init
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(srv.EngineDied):
                eng.restart()
        self.assertIs(eng.proc, old_proc, "failed spawn kept old exited process")
        self.assertEqual(len(eng.unusable_restarts), 3, "counted once on first attempt")
        _restart(eng)
        self.assertEqual(len(eng.starts), 1, "retry succeeds without re-counting old proc")
        self.assertEqual(len(eng.unusable_restarts), 3, "same dead process not counted twice")
        self.assertIsNot(eng.proc, old_proc)
        _self_end(eng)
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(srv.EngineUnusable):
                eng.restart()
        self.assertEqual(len(eng.starts), 1, "new process self-exit hits cap as expected")

    def test_cooldown_blocks_before_counting_self_exit(self):
        eng = _engine(cap=3)
        eng.unusable_restarts = [eng.clock.t - 20, eng.clock.t - 10]
        eng.restart_failures = eng.RESTART_TRIES
        eng.restart_failed_at = time.monotonic()
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(srv.EngineDied):
                eng.restart()
        self.assertEqual(len(eng.unusable_restarts), 2, "cooldown rejection does not consume cap")
        self.assertEqual(eng.starts, [])

    def test_err_first_restart_is_not_counted_twice(self):
        eng = _engine(code=None)                       # the ERR arrives while the process still runs
        with redirect_stdout(io.StringIO()):
            kind = eng._note_err("fast prefill: quarantined (no drain proof)")
        self.assertIs(kind, True)
        self.assertEqual(len(eng.unusable_restarts), 1)
        _self_end(eng)                                 # then it ends itself
        eng.unusable = "fast prefill: quarantined (no drain proof)"     # set by _note_err (kept by _self_end)
        _restart(eng)
        self.assertEqual(len(eng.starts), 1)
        self.assertEqual(len(eng.unusable_restarts), 1, "the ERR's restart, once")

    def test_err_first_at_the_cap_stays_held(self):
        eng = _engine(code=None)
        eng.unusable_restarts = [eng.clock.t - 1] * 3
        with redirect_stdout(io.StringIO()):
            kind = eng._note_err("fast prefill: quarantined (no drain proof)")
        self.assertEqual(kind, "capped")
        _self_end(eng)
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(srv.EngineUnusable) as cm:
                eng.restart()
        self.assertEqual(eng.starts, [], "the cap's answer holds although the process is gone")
        self.assertIn("fast prefill: quarantined (no drain proof)", str(cm.exception))

    def test_err_first_with_restart_on_unusable_false(self):
        eng = _engine(code=None, restart_on_unusable=False)
        with redirect_stdout(io.StringIO()):
            self.assertIs(eng._note_err("fast prefill: quarantined (no drain proof)"), False)
        _self_end(eng)
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(srv.EngineUnusable):
                eng.restart()
        self.assertEqual(eng.starts, [])


class SelfExitSafeModeTests(unittest.TestCase):
    def test_strike_from_the_err_degrades_past_the_cap(self):
        eng = _engine(code=None, safe_mode=True)
        eng.unusable_restarts = [eng.clock.t - 1] * 3          # at the cap
        eng._safe_mode_strikes = [eng.clock.t - 1]             # one strike already
        with redirect_stdout(io.StringIO()):
            kind = eng._note_err("fast prefill: quarantined (no drain proof)")
        self.assertIs(kind, True, "the degraded restart goes through")
        self.assertTrue(eng._safe_mode_degraded)
        _self_end(eng)
        eng.unusable = "fast prefill: quarantined (no drain proof)"
        _restart(eng)
        self.assertEqual(len(eng.starts), 1)
        self.assertFalse(srv._has_fast_prefill_args(eng.starts[0]), "started without the fast prefill")
        self.assertFalse(eng._degraded_restart_pending)

    def test_strike_without_err_degrades_past_the_cap_once(self):
        eng = _engine(safe_mode=True)
        eng.unusable_restarts = [eng.clock.t - 1] * 3          # at the cap
        eng._safe_mode_strikes = [eng.clock.t - 1]
        with redirect_stdout(io.StringIO()):
            self.assertTrue(eng._record_fast_strike("died_in_fast"))     # the EOF in the fast prefill
        self.assertTrue(eng._degraded_restart_pending)
        _restart(eng)
        self.assertEqual(len(eng.starts), 1, "the one degraded restart")
        self.assertFalse(srv._has_fast_prefill_args(eng.starts[0]))
        self.assertFalse(eng._degraded_restart_pending)
        _self_end(eng)                                         # ends itself once more: held by the cap again
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(srv.EngineUnusable):
                eng.restart()
        self.assertEqual(len(eng.starts), 1)

    def test_safe_mode_below_its_strikes_keeps_the_cap(self):
        eng = _engine(safe_mode=True)
        eng.unusable_restarts = [eng.clock.t - 1] * 3
        with redirect_stdout(io.StringIO()):
            self.assertFalse(eng._record_fast_strike("died_in_fast"))    # 1 of 2: no degradation
        self.assertFalse(eng._degraded_restart_pending)
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(srv.EngineUnusable):
                eng.restart()
        self.assertEqual(eng.starts, [])

    def test_safe_mode_off_records_nothing(self):
        eng = _engine(safe_mode=False)
        with redirect_stdout(io.StringIO()):
            self.assertFalse(eng._record_fast_strike("died_in_fast"))
        self.assertFalse(eng._degraded_restart_pending)
        self.assertEqual(eng.safe_mode_state(), None)


class GenerateErrTests(unittest.TestCase):
    """The fixed ERR line through _generate: an unusable engine's answer, and the restart that follows."""

    def _gen_engine(self, **kw):
        eng = _engine(code=None, **kw)
        eng.lines = queue.Queue()
        eng.prefill_quiet_poll_s = 0.05
        eng.progress = None
        return eng

    def _run(self, eng):
        cancel = threading.Event()
        with redirect_stdout(io.StringIO()):
            try:
                list(eng._generate([1, 2, 3], 4, {}, cancel))
            except Exception as e:                    # noqa: BLE001 - the test looks at it
                return e
        return None

    def test_fixed_line_restarts_with_the_next_request(self):
        fixed = _cxx_literal("src/glm/serve_fast_prefill.hpp", "kServeQuarantineErrLine")
        eng = self._gen_engine()
        eng.lines.put(fixed)
        e = self._run(eng)
        self.assertIsInstance(e, srv.EngineUnusable)
        self.assertIn("started again with the next request", str(e))
        self.assertEqual(len(eng.unusable_restarts), 1)
        self.assertFalse(eng.alive())
        _self_end(eng)
        eng.unusable = eng.unusable or "x"
        _restart(eng)
        self.assertEqual(len(eng.starts), 1)
        self.assertEqual(len(eng.unusable_restarts), 1)

    def test_fixed_line_strikes_in_safe_mode(self):
        fixed = _cxx_literal("src/glm/serve_fast_prefill.hpp", "kServeQuarantineErrLine")
        eng = self._gen_engine(safe_mode=True)
        eng.lines.put(fixed)
        self._run(eng)
        self.assertEqual(len(eng._safe_mode_strikes), 1, "the fixed ERR is a fast prefill strike")

    def test_fixed_line_at_the_cap(self):
        fixed = _cxx_literal("src/glm/serve_fast_prefill.hpp", "kServeQuarantineErrLine")
        eng = self._gen_engine()
        eng.unusable_restarts = [eng.clock.t - 1] * 3
        eng.lines.put(fixed)
        e = self._run(eng)
        self.assertIsInstance(e, srv.EngineUnusable)
        self.assertIn("not started again automatically", str(e))
        _self_end(eng)
        with redirect_stdout(io.StringIO()):
            with self.assertRaises(srv.EngineUnusable):
                eng.restart()
        self.assertEqual(eng.starts, [])


if __name__ == "__main__":
    unittest.main()
