"""GLMNEXT-32 Phase 2 (the Phase 2 design, sec. 5.2): server.py / launcher.py with no engine (CPU only).

Run from the repository root:  python -I -m unittest discover -s serve/tests
"""
from __future__ import annotations

import http.client
import importlib.util
import io
import json
import queue
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import serve.server as srv  # noqa: E402


def _load_launcher():
    spec = importlib.util.spec_from_file_location("seidan_launcher_under_test", ROOT / "scripts" / "launcher.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Tok:
    eog_ids = [0]

    def encode(self, text, parse_special=True):
        return [1]


class _FakeEngine:
    """The engine attributes Service reads (no process)."""

    def __init__(self, info=None, prefix_cache=False):
        self.info = dict(info or {})
        self.max_context = 4096
        self.last = {}
        self.prefix_cache = prefix_cache
        self.calls = []
        self.answer = None                      # an exception to raise, or None

    def prefix_cache_clear(self, scope="all", timeout_s=10.0):
        self.calls.append((scope, timeout_s))
        if self.answer is not None:
            raise self.answer
        return {"scope": scope, "slots": 1, "pins": 0, "used_mib": 7, "pin_used_mib": 0}


class _CheckedLock:
    """status_lock stand-in that records whether it is held (prefix_cache_state is only touched under it)."""

    def __init__(self):
        self._lock = threading.RLock()
        self.depth = 0

    def __enter__(self):
        self._lock.acquire()
        self.depth += 1
        return self

    def __exit__(self, *exc):
        self.depth -= 1
        self._lock.release()
        return False

    def acquire(self, *a, **k):
        ok = self._lock.acquire(*a, **k)
        if ok:
            self.depth += 1
        return ok

    def release(self):
        self.depth -= 1
        self._lock.release()


class _CheckedService(srv.Service):
    violations = 0

    @property
    def prefix_cache_state(self):
        lock = self.__dict__.get("status_lock")
        if isinstance(lock, _CheckedLock) and lock.depth == 0:
            type(self).violations += 1
        return self.__dict__.get("_pcs")

    @prefix_cache_state.setter
    def prefix_cache_state(self, value):
        lock = self.__dict__.get("status_lock")
        if isinstance(lock, _CheckedLock) and lock.depth == 0:
            type(self).violations += 1
        self.__dict__["_pcs"] = value


def _service(info=None, engine=None, cls=srv.Service):
    eng = engine if engine is not None else _FakeEngine(info)
    return cls(eng, _Tok(), None), eng


def _done(extra=""):
    return "DONE 3 5000 120.5 80.0 stop 0 0 4096 10 20" + extra


_PIN_DONE = (" prompt_reuse_reason=ram_cache prefix_cache_kind=pin prefix_cache_reused=4096 prefix_cache_restore_us=1500"
             " prefix_cache_save_us=2000 prefix_pin_len=0 prefix_pin_saved=0 prefix_pin_promoted=0 prefix_pin_save_us=0"
             " prefix_pin_reason=no_gain prefix_pin_route=none prefix_cache_slots=3 prefix_cache_pins=1"
             " prefix_cache_used_mib=900 prefix_cache_pin_used_mib=300 prefix_cache_hits=5 prefix_cache_misses=5"
             " prefix_cache_evictions=1 prefix_cache_pin_hits=2 prefix_cache_pin_saves=1 prefix_cache_pin_demotions=0"
             " prefix_cache_no_room=0 prefix_cache_reserve_overrun=0")


def _parse(line):
    eng = srv.StrataEngine.__new__(srv.StrataEngine)
    return eng._parse_done(line)


class DoneParseTests(unittest.TestCase):
    def test_m1_ram_cache_reasons(self):
        for reason in ("ram_cache", "ram_restore_failed"):
            last = _parse(_done(f" prompt_snapshot_used=0 prompt_reuse_reason={reason}"))
            self.assertEqual(last.get("prompt_reuse_reason"), reason)
            sub = srv._build_prefix_subobject(last)
            self.assertEqual(sub["reuse_reason"], reason, "M1: not other_redacted any more")

    def test_positional_fields_unchanged(self):
        plain = _parse(_done())
        with_keys = _parse(_done(_PIN_DONE))
        for k in ("generated", "prompt_tokens", "prompt_ms", "decode_ms", "finish", "reused", "hits", "lookups"):
            self.assertEqual(plain[k], with_keys[k])

    def test_prefix_cache_keys(self):
        last = _parse(_done(_PIN_DONE))
        self.assertEqual(last["prefix_cache_kind"], "pin")
        self.assertEqual(last["prefix_pin_reason"], "no_gain")
        self.assertEqual(last["prefix_pin_route"], "none")
        self.assertEqual(last["prefix_cache_reused"], 4096)
        self.assertEqual(last["prefix_cache_slots"], 3)
        sub = srv._build_prefix_cache_subobject(last)
        self.assertEqual(sub, {"kind": "pin", "reused": 4096, "pin_len": 0, "pin_saved": False, "pin_promoted": False,
                               "pin_reason": "no_gain", "pin_route": "none", "restore_ms": 1.5, "save_ms": 2.0,
                               "pin_save_ms": 0.0})

    def test_bad_values_ignored(self):
        last = _parse(_done(" prefix_cache_kind=weird prefix_pin_reason=TOKENS prefix_pin_route=x"
                            " prefix_cache_reused=-5 prefix_cache_slots=1e3 prefix_cache_hits=" + "9" * 21 +
                            " prefix_cache_secret=12 prefix_cache_pins=２"))
        for k in ("prefix_cache_kind", "prefix_pin_reason", "prefix_pin_route", "prefix_cache_reused",
                  "prefix_cache_slots", "prefix_cache_hits", "prefix_cache_secret", "prefix_cache_pins"):
            self.assertNotIn(k, last, k)
        self.assertIsNone(srv._build_prefix_cache_subobject(last))

    def test_no_keys_no_subobject(self):
        self.assertIsNone(srv._build_prefix_cache_subobject(_parse(_done())))


class StatusTests(unittest.TestCase):
    def test_disabled_json_unchanged(self):
        svc, _ = _service({})
        m = svc.metrics()
        self.assertEqual(set(m), {"engine", "live", "requests", "requests_kept", "totals", "hardware",
                                  "hardware_static", "history", "time"})
        self.assertNotIn("prefix_cache", svc.v1_status())
        self.assertIsNone(svc.prefix_cache_state)

    def test_auto_pin_state_from_finish_run(self):
        info = {"prefix_cache_pin": 1, "prefix_cache_budget_mib": 16384, "prefix_cache_pin_budget_mib": 4096}
        svc, _ = _service(info)
        m0 = svc.metrics()["prefix_cache"]
        self.assertEqual((m0["slots"], m0["pins"], m0["used_mib"]), (0, 0, 0))
        self.assertEqual(svc.metrics()["engine"]["prefix_cache_pin_budget_mib"], 4096)
        last = _parse(_done(_PIN_DONE))
        svc._finish_run([1] * 5000, 3, "stop", {}, threading.Event(), [], last, None)
        m = svc.metrics()["prefix_cache"]
        self.assertEqual((m["slots"], m["pins"], m["used_mib"], m["pin_used_mib"]), (3, 1, 900, 300))
        self.assertEqual((m["hits"], m["misses"], m["hit_rate"], m["pin_hits"], m["pin_saves"]), (5, 5, 0.5, 2, 1))
        v = svc.v1_status()["prefix_cache"]
        self.assertEqual(v, {"enabled": True, "auto_pin": True, "budget_gib": 16.0, "used_gib": 0.88, "slots": 3,
                             "pinned": 1, "hit_rate": 0.5})
        hist = svc.metrics()["requests"][0]
        self.assertEqual(hist["prefix_cache"]["kind"], "pin")
        self.assertEqual(hist["prompt_reuse_reason"], "ram_cache")

    def test_report_without_auto_pin(self):
        svc, _ = _service({"prefix_cache_pin": 0, "prefix_cache_budget_mib": 16384})
        v = svc.v1_status()["prefix_cache"]
        self.assertTrue(v["enabled"])
        self.assertFalse(v["auto_pin"])

    def test_state_only_under_status_lock(self):
        _CheckedService.violations = 0
        info = {"prefix_cache_pin": 1, "prefix_cache_budget_mib": 1024}
        svc = _CheckedService(_FakeEngine(info), _Tok(), None)
        svc.status_lock = _CheckedLock()
        _CheckedService.violations = 0                 # the constructor ran before the stand-in was installed
        svc._finish_run([1] * 10, 1, "stop", {}, threading.Event(), [], _parse(_done(_PIN_DONE)), None)
        svc.metrics()
        svc.v1_status()
        self.assertEqual(svc.prefix_cache_clear("pins")[0], 200)
        svc._prefix_cache_after_restart()
        self.assertEqual(_CheckedService.violations, 0)

    def test_restart_resets_state(self):
        svc, _ = _service({"prefix_cache_pin": 1, "prefix_cache_budget_mib": 1024})
        svc._finish_run([1] * 10, 1, "stop", {}, threading.Event(), [], _parse(_done(_PIN_DONE)), None)
        self.assertEqual(svc.metrics()["prefix_cache"]["slots"], 3)
        svc._prefix_cache_after_restart()
        self.assertEqual(svc.metrics()["prefix_cache"]["slots"], 0)
        self.assertEqual(svc.metrics()["prefix_cache"]["hits"], 0)

    def test_jsonl_record(self):
        tel = srv._ReqTelemetry("openai", 1)
        tel.record_run_result(_parse(_done(_PIN_DONE.replace("prefix_pin_save_us=0", "prefix_pin_save_us=3000"))),
                              None, 3, "stop", [])
        rec = tel.to_record()
        pc = rec["prefix_cache"]
        self.assertEqual((pc["save_ms"], pc["pin_save_ms"]), (2.0, 3.0), "M6: the turn save and the pin export apart")
        text = json.dumps(rec)
        self.assertNotIn("tokens_sha256", text)
        self.assertNotIn("block_hash", text)
        tel2 = srv._ReqTelemetry("openai", 2)
        tel2.record_run_result(_parse(_done()), None, 3, "stop", [])
        self.assertNotIn("prefix_cache", tel2.to_record())


class ClearTests(unittest.TestCase):
    def _svc(self, prefix=True):
        info = {"prefix_cache_pin": 1, "prefix_cache_budget_mib": 1024} if prefix else {}
        return _service(info)

    def test_success_updates_state_before_answer(self):
        svc, eng = self._svc()
        svc._finish_run([1] * 10, 1, "stop", {}, threading.Event(), [], _parse(_done(_PIN_DONE)), None)
        code, body = svc.prefix_cache_clear("all")
        self.assertEqual(code, 200)
        self.assertEqual(body["cleared"], "all")
        self.assertEqual(eng.calls[0][0], "all")
        m = svc.metrics()["prefix_cache"]
        self.assertEqual((m["slots"], m["pins"], m["used_mib"]), (1, 0, 7))
        self.assertEqual(svc.v1_status()["prefix_cache"]["slots"], 1)

    def test_errors(self):
        svc, eng = self._svc()
        self.assertEqual(svc.prefix_cache_clear("everything")[0], 400)
        self.assertEqual(svc.prefix_cache_clear(5)[0], 400)
        for exc, code in ((srv.PrefixCacheUnsupported("x"), 501), (ValueError("bad"), 400),
                          (srv.EngineDied("gone"), 503), (TimeoutError("slow"), 504), (RuntimeError("raw"), 500)):
            eng.answer = exc
            got, body = svc.prefix_cache_clear("pins")
            self.assertEqual(got, code, type(exc).__name__)
            if code == 500:
                self.assertNotIn("raw", json.dumps(body))
        eng.answer = None

    def test_fifo_busy(self):
        svc, _ = self._svc()
        svc.fifo.acquire()
        try:
            self.assertEqual(svc.prefix_cache_clear("all", fifo_timeout_s=0.05)[0], 503)
        finally:
            svc.fifo.release()

    def test_mock_engine(self):
        tok = _Tok()
        default = srv.MockEngine.__new__(srv.MockEngine)
        default.prefix_cache = False
        default.prefix_cache_clears = []
        svc = srv.Service(default, tok, None)
        self.assertEqual(svc.prefix_cache_clear("all")[0], 501)
        on = srv.MockEngine.__new__(srv.MockEngine)
        on.prefix_cache = True
        on.prefix_cache_clears = []
        svc2 = srv.Service(on, tok, None)
        code, body = svc2.prefix_cache_clear("turns")
        self.assertEqual((code, body["cleared"]), (200, "turns"))
        self.assertEqual(on.prefix_cache_clears, ["turns"])


class _Proc:
    def __init__(self):
        self.stdin = io.StringIO()

    def poll(self):
        return None


def _pipe_engine(info):
    eng = srv.StrataEngine.__new__(srv.StrataEngine)
    eng.proc = _Proc()
    eng.lines = queue.Queue()
    eng.info = dict(info)
    eng.exit_code = lambda: None
    return eng


class EnginePipeTests(unittest.TestCase):
    def test_sends_and_parses(self):
        eng = _pipe_engine({"prefix_cache_pin": 1})
        eng.lines.put("INFO prefix_cache_cleared scope=pins slots=2 pins=0 used_mib=12 pin_used_mib=0\n")
        res = eng.prefix_cache_clear("pins", 1.0)
        self.assertEqual(eng.proc.stdin.getvalue(), "PCACHE CLEAR pins\n")
        self.assertEqual(res, {"scope": "pins", "slots": 2, "pins": 0, "used_mib": 12, "pin_used_mib": 0})

    def test_not_sent_without_auto_pin(self):
        eng = _pipe_engine({})
        with self.assertRaises(srv.PrefixCacheUnsupported):
            eng.prefix_cache_clear("all", 1.0)
        self.assertEqual(eng.proc.stdin.getvalue(), "")

    def test_err_lines_eof_timeout(self):
        eng = _pipe_engine({"prefix_cache_pin": 1})
        eng.lines.put("ERR expected GEN\n")
        with self.assertRaises(srv.PrefixCacheUnsupported):
            eng.prefix_cache_clear("all", 1.0)
        eng.lines.put("ERR prefix_cache_clear bad_scope\n")
        with self.assertRaises(ValueError):
            eng.prefix_cache_clear("all", 1.0)
        eng.lines.put(None)
        with self.assertRaises(srv.EngineDied):
            eng.prefix_cache_clear("all", 1.0)
        self.assertIsNone(eng.lines.get_nowait(), "EOF stays visible to the next reader")
        with self.assertRaises(TimeoutError):
            eng.prefix_cache_clear("all", 0.1)

    def test_late_answer_is_state_not_token(self):
        eng = _pipe_engine({"prefix_cache_pin": 1, "prefix_cache_budget_mib": 1024})
        eng.prefix_diag = None
        eng.prefill_quiet_poll_s = 1.0
        eng.can_stop = False
        eng.report_dir = None
        eng._in_fast_prefill = lambda: False
        for line in ("INFO prefix_cache_cleared scope=all slots=0 pins=0 used_mib=0 pin_used_mib=0\n", "T 5\n",
                     _done(_PIN_DONE.replace("prefix_cache_slots=3", "prefix_cache_slots=9")) + "\n"):
            eng.lines.put(line)
        tokens = [t for t in eng._generate([1, 2, 3], 3, {}, threading.Event()) if t is not None]
        self.assertEqual(tokens, [5])
        self.assertEqual(eng.prefix_cache_late_clear["slots"], 0)
        svc = srv.Service(eng, _Tok(), None)
        svc._note_prefix_cache(None)
        with svc.status_lock:
            self.assertEqual(svc.prefix_cache_state["slots"], 0)
        self.assertIsNone(eng.prefix_cache_late_clear)

    def test_late_clear_is_older_than_the_next_done(self):
        svc, eng = _service({"prefix_cache_pin": 1, "prefix_cache_budget_mib": 1024})
        eng.prefix_cache_late_clear = {"scope": "all", "slots": 0, "pins": 0, "used_mib": 0, "pin_used_mib": 0}
        with svc.status_lock:
            svc._note_prefix_cache({"prefix_cache_slots": 9, "prefix_cache_pins": 2, "prefix_cache_used_mib": 700,
                                    "prefix_cache_pin_used_mib": 200})
            st = dict(svc.prefix_cache_state)
        self.assertEqual((st["slots"], st["pins"], st["used_mib"], st["pin_used_mib"]), (9, 2, 700, 200))
        self.assertIsNone(eng.prefix_cache_late_clear)
        eng.prefix_cache_late_clear = {"scope": "all", "slots": 0, "pins": 0, "used_mib": 0, "pin_used_mib": 0}
        svc._prefix_cache_after_restart()
        self.assertIsNone(eng.prefix_cache_late_clear, "a restart drops a stale late clear")


class HttpTests(unittest.TestCase):
    def test_endpoint_and_auth(self):
        svc, eng = _service({"prefix_cache_pin": 1, "prefix_cache_budget_mib": 1024})
        svc.api_key = "k123"
        httpd = srv.ThreadingHTTPServer(("127.0.0.1", 0), srv.make_handler(svc))
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            def post(body, key=None):
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                headers = {"Content-Type": "application/json", "Host": "127.0.0.1"}
                if key:
                    headers["Authorization"] = f"Bearer {key}"
                c.request("POST", "/v1/prefix_cache/clear", body=json.dumps(body), headers=headers)
                r = c.getresponse()
                out = (r.status, json.loads(r.read() or b"{}"))
                c.close()
                return out
            self.assertEqual(post({"scope": "all"})[0], 401)
            self.assertEqual(eng.calls, [])
            code, body = post({"scope": "pins"}, "k123")
            self.assertEqual((code, body["cleared"]), (200, "pins"))
            self.assertEqual(post({}, "k123")[1]["cleared"], "all")
            self.assertEqual(post({"scope": "nope"}, "k123")[0], 400)
        finally:
            httpd.shutdown()
            httpd.server_close()


class LauncherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.L = _load_launcher()

    def test_unspecified_is_unchanged(self):
        r = self.L.resolve_prefix_cache
        self.assertEqual(r({"prefix_cache_ram_gib": 16})[0], ["--prefix-cache-ram-gib", "16"])
        self.assertEqual(r({"prefix_cache_ram_gib": 0})[0], [])
        self.assertEqual(r({})[0], ["--prefix-cache-ram-gib", "16"])

    def test_float_gib(self):
        r = self.L.resolve_prefix_cache
        self.assertEqual(r({"prefix_cache_ram_gib": 16.5})[0], ["--prefix-cache-ram-gib", "16.5"])
        self.assertEqual(r({"prefix_cache_ram_gib": 16.0})[0], ["--prefix-cache-ram-gib", "16"])
        self.assertEqual(r({"prefix_cache_ram_gib": "8.25"})[0], ["--prefix-cache-ram-gib", "8.25"])
        for bad in (-1, float("nan"), float("inf"), "x", None, True, False):
            self.assertEqual(r({"prefix_cache_ram_gib": bad})[0], [], repr(bad))

    def test_auto_pin(self):
        r = self.L.resolve_prefix_cache
        self.assertEqual(r({"prefix_cache_ram_gib": 16, "prefix_cache_auto_pin": True})[0],
                         ["--prefix-cache-ram-gib", "16", "--prefix-cache-auto-pin", "1"])
        args, note = r({"prefix_cache_ram_gib": 0, "prefix_cache_auto_pin": True})
        self.assertEqual(args, ["--prefix-cache-ram-gib", "0", "--prefix-cache-auto-pin", "0"])
        self.assertIn("auto-pin OFF (prefix_cache_ram_gib=0)".split(" (")[0], note)
        self.assertIn("prefix_cache_ram_gib=0", note)
        self.assertEqual(r({"prefix_cache_ram_gib": 16, "prefix_cache_auto_pin": False})[0],
                         ["--prefix-cache-ram-gib", "16", "--prefix-cache-auto-pin", "0"])
        self.assertEqual(r({"prefix_cache_ram_gib": 0, "prefix_cache_auto_pin": False})[0],
                         ["--prefix-cache-auto-pin", "0"])
        self.assertEqual(r({"prefix_cache_ram_gib": 16, "prefix_cache_auto_pin": "true"})[0][-1], "1")

    def test_default_settings(self):
        d = json.loads((ROOT / "config" / "user_settings.default.json").read_text(encoding="utf-8"))
        self.assertIs(d.get("prefix_cache_auto_pin"), False)
        self.assertIs(self.L.DEFAULT_SETTINGS.get("prefix_cache_auto_pin"), False)
        self.assertIsInstance(self.L.DEFAULT_SETTINGS.get("prefix_cache_ram_gib"), float)


if __name__ == "__main__":
    unittest.main()
