"""Host coverage for launcher presets, VRAM guards and KDA precedence."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts import launcher
from serve import server


def gpu(total=32607, *, free=None, cc=(12, 0), uuid="GPU-primary", index=0):
    return {"index": str(index), "index_int": index, "name": uuid, "uuid": uuid,
            "vram_mib": total, "free_vram_mib": total if free is None else free,
            "cc_major": cc[0], "cc_minor": cc[1], "compute_cap": f"{cc[0]}.{cc[1]}"}


def recommend(model, device, profile="standard", keep=True, **settings):
    return launcher.recommend_settings_for_hardware(
        {**launcher.DEFAULT_SETTINGS, "model_key": model, **settings},
        [device] if device else [], profile=profile, preserve_ready_model=keep, total_ram_gib=160,
        pack_status=lambda *_: (True, "ready"),
    )[0]


def runtime_arg(cfg, name):
    return cfg["args"][cfg["args"].index(name) + 1]


class PresetTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(directory)
        self.settings = self.root / "config" / "user_settings.json"
        self.active = self.settings.with_name("runtime-active.json")
        self.enterContext(patch.multiple(launcher, ROOT=self.root, CONFIG_DIR=self.settings.parent,
                                         SETTINGS_PATH=self.settings, ACTIVE_CONFIG_PATH=self.active))
        self.detect = self.enterContext(patch.object(launcher, "detect_gpus", return_value=[gpu()]))
        self.enterContext(patch.object(launcher, "detect_memory_gib", return_value=(160, 140)))
        self.enterContext(patch.object(launcher, "pack_ready_status", return_value=(True, "ready")))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))

    def cli(self, *args):
        with patch.object(sys, "argv", ["launcher.py", *args]):
            return launcher.main()

    def edit(self, settings, *answers):
        with patch("builtins.input", side_effect=[*answers, "0"]):
            return launcher.edit_settings_menu(settings.copy())

    def test_presets_in_all_vram_tiers(self):
        cases = [
            (gpu(), "iq3", "standard", (262144, "fp16", 2048, 12.5)),
            (gpu(), "iq2", "standard", (262144, "fp16", 2048, 14.25)),
            (gpu(), "iq3", "speed", (262144, "q8", 2048, 14.0)),
            (gpu(), "iq2", "speed", (262144, "q8", 2048, 15.25)),
            (gpu(24564, cc=(8, 9)), "iq3", "standard", (262144, "fp16", 256, 8.0)),
            (gpu(24564, cc=(8, 9)), "iq2", "speed", (262144, "fp16", 256, 9.0)),
            (gpu(16303, cc=(8, 9)), "iq3", "standard", (131072, "q4", 128, 3.4)),
            (gpu(16303, cc=(12, 0)), "iq2", "standard", (131072, "q8", 256, 3.8)),
        ]
        for device, model, profile, expected in cases:
            with self.subTest(device=device["vram_mib"], model=model, profile=profile):
                settings = recommend(model, device, profile)
                self.assertEqual(tuple(settings[field] for field in launcher.PRESET_FIELDS[1:]), expected)
                self.assertTrue(launcher.matching_auto_profile(settings, device))

    def test_promotion_boundaries_and_missing_gpu_data(self):
        self.assertEqual(recommend("iq2", gpu(31999))["cache_gib"], 12.5)
        self.assertEqual(recommend("iq3", gpu(32000), "speed")["kv_cache_quant"], "q8")
        self.assertEqual(recommend("iq3", gpu(32000))["cache_gib"], 12.25)
        self.assertEqual(recommend("iq3", gpu(32768))["cache_gib"], 12.5)
        self.assertEqual(recommend("iq2", gpu(32768))["cache_gib"], 14.25)
        self.assertEqual(recommend("iq2", gpu(cc=(12, 1)))["cache_gib"], 12.5)
        self.assertEqual(recommend("iq2", gpu(), model_source="unsloth")["cache_gib"], 12.5)
        self.assertEqual(recommend("iq2", dict(gpu(), free_vram_mib=None))["cache_gib"], 12.5)
        self.assertEqual(recommend("iq3", None)["preset_origin"], "manual")
        for total in (15799, 15800, 18999, 19000, 22999, 23000, 27999, 28000):
            with self.subTest(total=total):
                self.assertGreater(recommend("iq2", gpu(total))["cache_gib"], 0)

    def test_loaded_origin_requires_all_fields_and_gpu_identity(self):
        device = gpu()
        settings = recommend("iq2", device)
        launcher.save_settings(settings)
        self.assertEqual(launcher.load_settings([device])["preset_origin"], "auto")
        for key, value in (("model_key", "iq3"), ("cache_gib", 12.5), ("max_batch", 1024),
                           ("context", 131072), ("kv_cache_quant", "q8")):
            with self.subTest(key=key):
                launcher.save_settings({**settings, key: value})
                self.assertEqual(launcher.load_settings([device])["preset_origin"], "manual")
        launcher.save_settings(settings)
        self.assertEqual(launcher.load_settings([gpu(uuid="GPU-other")])["preset_origin"], "manual")
        self.assertEqual(launcher.load_settings([gpu(32606)])["preset_origin"], "manual")

    def test_calibrated_legacy_file_survives_start_preparation(self):
        self.settings.parent.mkdir()
        self.settings.write_text(json.dumps({"hardware_calibrated": True, "cache_gib": 12.5, "max_batch": 2048}))
        settings = launcher.load_settings([gpu()])
        self.assertIs(launcher.ensure_hardware_calibrated(settings, [gpu()]), settings)
        self.assertEqual(launcher.prepare_runtime_settings(settings, [gpu()])["cache_gib"], 12.5)
        self.assertEqual(settings["preset_origin"], "manual")

    def test_m1_menu_and_cli_budget_regressions(self):
        for device, model, profile, menu, changes, menu_expected, cli_expected in (
            (gpu(), "iq2", "standard", ("1", "2"), ("model_key=iq3",), 12.5, 13.0),
            (gpu(), "iq3", "speed", ("q", "1"), ("kv_cache_quant=fp16",), 13.0, 13.0),
            (gpu(), "iq2", "speed", ("1", "2", "q", "1"), ("model_key=iq3", "kv_cache_quant=fp16"), 13.0, 13.0),
            (gpu(24564, cc=(8, 9)), "iq2", "standard", ("1", "2"), ("model_key=iq3",), 8.0, 8.0),
        ):
            with self.subTest(vram=device["vram_mib"], model=model, profile=profile):
                self.detect.return_value = [device]
                saved = recommend(model, device, profile)
                menu_settings = self.edit(saved, *menu)
                self.assertEqual(menu_settings["cache_gib"], menu_expected)
                self.assertEqual((menu_settings["model_key"], menu_settings["kv_cache_quant"]), ("iq3", "fp16"))
                launcher.save_settings(saved)
                args = [item for change in changes for item in ("--set", change)]
                self.assertEqual(self.cli(*args, "--generate-config"), 0)
                settings = launcher.load_settings([device])
                self.assertEqual(settings["cache_gib"], cli_expected)
                self.assertEqual(settings["preset_origin"], "manual")
                self.assertEqual(float(runtime_arg(json.loads(self.active.read_text()), "--cache-gib")), cli_expected)

    def test_manual_context_and_cache_edit_only_lower_cache(self):
        device = gpu()
        settings = {**recommend("iq3", device), "context": 131072, "cache_gib": 14.0}
        changed = self.edit(settings, "2", "5")
        self.assertEqual((changed["context"], changed["cache_gib"]), (262144, 13.0))
        changed = self.edit(changed, "6", "30")
        self.assertEqual((changed["context"], changed["cache_gib"]), (262144, 13.0))
        self.assertEqual(self.edit(changed, "2", "4")["cache_gib"], 13.0)

    def test_cli_and_z_model_selection(self):
        self.assertEqual(self.cli("--auto-recommend"), 0)
        self.assertEqual(launcher.load_settings()["model_key"], "iq2")
        self.assertEqual(self.cli("--auto-recommend", "--model", "auto", "--profile", "speed"), 0)
        settings = launcher.load_settings()
        self.assertEqual((settings["model_key"], settings["cache_gib"]), ("iq3", 14.0))
        self.assertEqual(self.edit(settings, "z", "1")["cache_gib"], 12.5)
        self.assertEqual(self.edit(settings, "z", "2")["cache_gib"], 14.0)

    def test_explicit_settings_survive_uncalibrated_start(self):
        with patch.object(launcher, "pack_ready_status", return_value=(False, "stub pack")) as pack:
            # Stop at the pack check and exercise the real --start path up to that point.
            self.assertEqual(self.cli("--set", "model_key=iq3", "--set", "context=65536",
                                      "--set", "kv_cache_quant=q4", "--set", "cache_gib=4.0",
                                      "--set", "max_batch=512", "--start"), 1)
        pack.assert_called_once_with("iq3", "huihui")
        settings = launcher.load_settings()
        self.assertEqual(tuple(settings[key] for key in launcher.PRESET_FIELDS), ("iq3", 65536, "q4", 512, 4.0))
        self.assertTrue(settings["hardware_calibrated"])

    def test_preflight_peak_margin_in_mib(self):
        settings = recommend("iq2", gpu())
        required = 32607 - 3090.0 + int(1024 * (14.25 - 12.5)) + 1156
        for delta, cache in ((-1, 14.0), (0, 14.25), (1, 14.25)):
            with self.subTest(delta=delta):
                self.assertEqual(launcher.apply_launch_vram_gate(settings, gpu(free=required + delta))["cache_gib"], cache)
        self.assertEqual(settings["cache_gib"], 14.25)
        # Realistic desktop free VRAM (~1 GiB display usage): never derate below verified v0.2.0 12.5 GiB baseline
        iq3_std = recommend("iq3", gpu())
        self.assertEqual(launcher.apply_launch_vram_gate(iq3_std, gpu(free=31600))["cache_gib"], 12.5)
        legacy_manual = {**launcher.DEFAULT_SETTINGS, "hardware_calibrated": True, "model_key": "iq3", "cache_gib": 12.5, "max_batch": 2048}
        self.assertEqual(launcher.apply_launch_vram_gate(legacy_manual, gpu(free=31600))["cache_gib"], 12.5)
        self.assertEqual(launcher.apply_launch_vram_gate(legacy_manual, gpu(free=30975))["cache_gib"], 12.5)
        # Extreme pressure below FastPF floor: auto refuses with actionable guidance
        self.assertIsNone(launcher.apply_launch_vram_gate(iq3_std, gpu(free=27000)))
        self.assertIn("[Z]", self.output.getvalue())
        self.assertEqual(launcher.apply_launch_vram_gate(settings, dict(gpu(), free_vram_mib=None))["cache_gib"], 12.5)

    def test_24gb_busy_gate_is_transient(self):
        for model, threshold, expected in (("iq3", 22000, 7.75), ("iq2", 22000, 8.75)):
            device = gpu(24564, free=threshold, cc=(8, 9))
            settings = recommend(model, device)
            self.assertEqual(launcher.apply_launch_vram_gate(settings, device)["cache_gib"], expected)
            self.assertEqual(settings["cache_gib"], expected + 0.25)
        # Heavy pressure on 24GB warns and derates at most 0.25 GiB without refusing launch (auto & manual)
        busy_24g = gpu(24564, free=19000, cc=(8, 9))
        auto_24g = recommend("iq3", busy_24g)
        self.assertEqual(launcher.apply_launch_vram_gate(auto_24g, busy_24g)["cache_gib"], 7.75)
        manual_low = {**launcher.DEFAULT_SETTINGS, "hardware_calibrated": True, "model_key": "iq3", "cache_gib": 5.0, "max_batch": 256}
        self.assertEqual(launcher.apply_launch_vram_gate(manual_low, busy_24g)["cache_gib"], 5.0)
        manual_q8 = {**launcher.DEFAULT_SETTINGS, "hardware_calibrated": True, "model_key": "iq3", "kv_cache_quant": "q8", "cache_gib": 9.25, "max_batch": 256}
        self.assertEqual(launcher.apply_launch_vram_gate(manual_q8, busy_24g)["cache_gib"], 9.0)

    def test_server_uses_vram_guard_not_scripts_launcher(self):
        from serve import vram_guard
        self.assertIs(server.vram_headroom_low, vram_guard.vram_headroom_low)
        self.assertEqual(launcher.KDA_GRAPH_ALIASES, vram_guard.KDA_GRAPH_ALIASES)
        self.assertEqual(launcher.HEADROOM_MIB, vram_guard.HEADROOM_MIB)
        # 24GB Q3 Q8 exact latent ceiling stays <= 9.25 GiB (not 9.5)
        self.assertLessEqual(launcher.budget_limit_gib("iq3", "q8", 262144, 256, gpu(24564, cc=(8, 9))), 9.25)

    def test_headroom_log_and_guarded_next_launch_derating(self):
        settings = recommend("iq3", gpu())
        launcher.save_settings(settings)
        log = self.root / "engine.log"
        old = b"INFO proc_health free_vram_mib=100.0\n"
        log.write_bytes(old + b"INFO decode_summary free_vram_before_mib=1024.0 free_vram_after_mib=1024.0\n")
        self.assertIsNone(launcher.record_launch_headroom(log, len(old), settings, settings, [gpu()]))
        with log.open("ab") as stream:
            stream.write(b"INFO fast_prefill_request route=refused reason=free_below_reserve\n")
        running = {**settings, "cache_gib": 12.75}
        self.assertIn("free_below_reserve", launcher.record_launch_headroom(log, len(old), settings, running, [gpu()]))
        disk = launcher.load_settings()
        self.assertEqual(disk["cache_gib"], 12.5)
        self.assertTrue(launcher.matching_auto_profile(disk, gpu()))
        launcher.save_settings({**disk, "cache_gib": 11.0})
        self.assertIn("検討", launcher.record_launch_headroom(log, len(old), disk, disk, [gpu()]))
        self.assertEqual(launcher.load_settings()["cache_gib"], 11.0)

    def test_start_uses_budget_and_saves_next_launch_headroom(self):
        device = gpu()
        settings = recommend("iq2", device, v100_experts=0)
        launcher.save_settings(settings)
        exe = self.root / "engine.exe"
        exe.touch()

        def launch(*args, **kwargs):
            cfg = json.loads(self.active.read_text())
            self.assertEqual(runtime_arg(cfg, "--cache-gib"), "14")
            Path(cfg["log"]).write_text("INFO proc_health trigger=startup free_vram_mib=984.0\n")
            return Mock(stdout=io.StringIO(), wait=Mock(return_value=0), poll=Mock(return_value=0))

        self.detect.return_value = [gpu(free=32450)]
        with (
            patch.object(launcher, "resolve_engine_exe", return_value=exe),
            patch.object(launcher, "_create_win_kill_job", return_value=None),
            patch.object(launcher.subprocess, "Popen", side_effect=launch),
        ):
            self.assertEqual(self.cli("--start"), 0)
        saved = launcher.load_settings()
        self.assertEqual(saved["cache_gib"], 13.75)
        self.assertTrue(launcher.matching_auto_profile(saved, device))
        self.assertIn("vram_headroom_low=1", self.output.getvalue())

    def test_auto_recalculation_keeps_independent_runtime_settings(self):
        device = gpu()
        saved = recommend("iq2", device)
        saved.update(fast_prefill="off", v100_experts=8)
        changed = self.edit(saved, "1", "2")
        self.assertEqual(changed["cache_gib"], 12.5)
        self.assertEqual((changed["fast_prefill"], changed["v100_experts"]), ("off", 8))
        changed["cache_gib"] = 14.25
        launcher.record_auto_profile(changed, "standard", device)
        self.assertTrue(launcher.enforce_vram_budget(changed, [device]))
        self.assertEqual(changed["cache_gib"], 12.5)
        self.assertEqual((changed["fast_prefill"], changed["v100_experts"]), ("off", 8))

    def test_headroom_request_metrics(self):
        self.assertIsNone(launcher.vram_headroom_low("INFO fast_prefill_request free_before_call=0"))
        self.assertIsNone(launcher.vram_headroom_low("INFO proc_health free_vram_mib=-1.0"))
        self.assertIsNone(launcher.vram_headroom_low("INFO fast_prefill_open free_after_open=1073741824"))
        self.assertIn("1023.999999MiB", launcher.vram_headroom_low("INFO fast_prefill_open free_after_open=1073741823"))
        engine = server.StrataEngine.__new__(server.StrataEngine)
        engine._fast = {}
        with patch.object(engine, "_log_line"):
            engine._note_info("INFO fast_prefill_request route=refused reason=free_below_reserve")
        metrics = server._build_fast_prefill_subobject({"fast_prefill": engine._fast})
        self.assertTrue(metrics["vram_headroom_low"])
        self.assertEqual(metrics["vram_headroom_reason"], "free_below_reserve")

    def test_kda_env_resolution_and_precedence(self):
        key, sparsion, strata = launcher.KDA_GRAPH_ALIASES
        cfg, _ = launcher.build_runtime_config(launcher.DEFAULT_SETTINGS, [gpu()])
        self.assertEqual(cfg["env_defaults"], {key: "1"})
        self.assertEqual(server.child_env(cfg, {})[key], "1")
        for alias in (key, sparsion, strata):
            for value in ("0", "1", "", "invalid"):
                with self.subTest(alias=alias, value=value):
                    env = server.child_env(cfg, {alias: value})
                    self.assertEqual(env.get(key), value if alias == key else None)
                    self.assertEqual(env[alias], value)
        self.assertEqual(server.child_env(cfg, {key: "0", sparsion: "1"})[key], "0")
        for mode, value in (("on", "1"), ("off", "0")):
            explicit, _ = launcher.build_runtime_config({**launcher.DEFAULT_SETTINGS, "kda_graph_keyed": mode}, [gpu()])
            self.assertEqual(server.child_env(explicit, {key: "invalid", sparsion: ""})[key], value)
            self.assertNotIn("env_defaults", explicit)
        self.assertEqual(self.cli("--set", "kda_graph_keyed=off", "--generate-config"), 0)
        self.assertEqual(json.loads(self.active.read_text())["env"][key], "0")

    def test_kda_uses_exact_cc_of_visible_primary_gpu(self):
        secondary = gpu(cc=(7, 0), uuid="GPU-v100", index=1)
        primary = gpu()
        devices = [primary, secondary]
        for visible in ("1,0", "1", ""):
            selected = launcher.filter_visible_gpus(devices, visible)
            cfg, _ = launcher.build_runtime_config(launcher.DEFAULT_SETTINGS, selected)
            self.assertEqual(bool(cfg.get("env_defaults")), visible == "1,0")
        for cc in ((8, 0), (8, 9), (9, 0), (12, 1), (13, 0)):
            cfg, _ = launcher.build_runtime_config(launcher.DEFAULT_SETTINGS, [gpu(cc=cc)])
            self.assertNotIn("env_defaults", cfg)
        # IQ3 FP16 keeps engine default (K=0), while IQ3 Q8 and IQ2 offer K=1 in auto
        cfg_iq3_fp16, _ = launcher.build_runtime_config({**launcher.DEFAULT_SETTINGS, "model_key": "iq3", "kv_cache_quant": "fp16"}, [gpu()])
        self.assertNotIn("env_defaults", cfg_iq3_fp16)
        cfg_iq3_q8, _ = launcher.build_runtime_config({**launcher.DEFAULT_SETTINGS, "model_key": "iq3", "kv_cache_quant": "q8"}, [gpu()])
        self.assertEqual(cfg_iq3_q8["env_defaults"], {launcher.KDA_GRAPH_KEY: "1"})

    def test_runtime_speed_retains_native_v2q_default(self):
        device = gpu()
        settings = recommend("iq3", device, "speed")
        dll = self.root / "prefix_native.dll"
        with patch.object(launcher, "resolve_fast_prefill", return_value=(True, dll, "ON")):
            cfg, _ = launcher.build_runtime_config(settings, [device])
        self.assertEqual(runtime_arg(cfg, "--kv-cache-quant"), "q8")
        self.assertEqual(runtime_arg(cfg, "--max-batch"), "2048")
        self.assertEqual(runtime_arg(cfg, "--fast-prefill-reserve-mib"), "512")
        self.assertEqual(cfg["env"]["SEIDAN_FASTPF_KV_IN_PLACE"], "0")
        self.assertNotIn("SEIDAN_DSA_PARTIAL_V2_QUANT", cfg["env"])
