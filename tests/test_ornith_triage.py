"""Offline unit tests + eval harness checks for ornith_triage and its hook/planner integrations."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_ORIG_ATLAS_TELEMETRY = None


def setUpModule():
    global _ORIG_ATLAS_TELEMETRY
    _ORIG_ATLAS_TELEMETRY = os.environ.get("ATLAS_TELEMETRY")
    os.environ["ATLAS_TELEMETRY"] = "0"


def tearDownModule():
    if _ORIG_ATLAS_TELEMETRY is None:
        os.environ.pop("ATLAS_TELEMETRY", None)
    else:
        os.environ["ATLAS_TELEMETRY"] = _ORIG_ATLAS_TELEMETRY

ORCH_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ORCH_DIR not in sys.path:
    sys.path.insert(0, ORCH_DIR)

import nanogpt_client as ngc
import ornith_triage as ot


class TestDeterministicFilteringAndSignals(unittest.TestCase):
    def test_strips_ansi_dedupes_and_keeps_verbatim_errors(self):
        raw = (
            "\x1b[32mCompiling foo v0.1.0\x1b[0m\n"
            "test alpha ... ok\n"
            "warning: repeated noise\n"
            "warning: repeated noise\n"
            "warning: repeated noise\n"
            "\x1b[31merror[E0308]\x1b[0m: mismatched types at src/main.rs:42\n"
            "0 failed, 0 errors\n"
        )
        filtered, signals, raw_n, filt_n = ot.strip_and_extract(raw)
        self.assertGreater(raw_n, filt_n)
        self.assertIn("warning: repeated noise (x3)", filtered)
        self.assertNotIn("\x1b[31m", filtered)
        self.assertNotIn("Compiling foo", filtered)
        self.assertEqual(len(signals), 1)
        self.assertIn("error[E0308]: mismatched types at src/main.rs:42", signals[0])

    def test_diagnostic_prompt_detection_silent_on_chat(self):
        self.assertFalse(ot.is_diagnostic_prompt("Do you enjoy this architecture?"))
        self.assertFalse(ot.is_diagnostic_prompt("Generate 3 UI mockups for the launcher."))
        # Vague questions stay silent so PreInvocation doesn't run irrelevant probes
        self.assertFalse(ot.is_diagnostic_prompt("My USB controller feels weird, why is that happening?"))
        self.assertTrue(ot.is_diagnostic_prompt("agy-notch.service crashed again, why did it fail?"))
        self.assertTrue(ot.is_diagnostic_prompt("I hit a segfault / OOM kill on rustc"))
        self.assertEqual(
            ot.extract_unit_names("Check agy-notch.service and syncthing.service"),
            ["agy-notch.service", "syncthing.service"],
        )

    def test_focus_query_prioritizes_relevant_lines_over_apparmor_spam(self):
        spam = "\n".join(
            f'apparmor="DENIED" info="Failed name lookup - disconnected path" error=-13 profile="tar" #{i}'
            for i in range(15)
        )
        real = (
            "Jan 01 16:35:04 Moonlight kernel: usb 1-4.4: Product: DualSense Wireless Controller\n"
            "Jan 01 17:59:20 Moonlight kernel: usb 1-3.4: USB disconnect, device number 7\n"
        )
        filtered, signals, _r, _f, _sup = ot.strip_and_extract_ex(
            spam + "\n" + real,
            max_signals=5,
            focus_query="Did the DualSense USB controller disconnect?",
        )
        self.assertTrue(any("DualSense" in s for s in signals))
        self.assertTrue(any("USB disconnect" in s for s in signals))
        self.assertIn("DualSense", filtered)

    def test_quoted_transcript_services_do_not_trigger_auto_triage(self):
        pasted = (
            "> Jan 01 foo\n"
            "│ Ignoring duplicate 'mako.service'\n"
            "```text\n"
            "bad.service crashed\n"
            "```\n"
            "What do you think of this output?"
        )
        self.assertFalse(ot.is_diagnostic_prompt(pasted))
        self.assertEqual(ot.extract_unit_names(pasted), [])
        # Unquoted real mention still fires
        self.assertEqual(ot.extract_unit_names("Check cleanup-audit.service please"), ["cleanup-audit.service"])

    def test_inline_backticks_do_not_swallow_prompt_and_service_clean_status(self):
        p = "```cargo test``` then check foo.service please"
        self.assertEqual(ot.extract_unit_names(p), ["foo.service"])
        # Wait: line starting with ``` with inline close must NOT toggle in_fence
        p2 = "```cargo test```\nCheck bar.service please"
        self.assertTrue(ot.is_diagnostic_prompt(p2))
        self.assertEqual(ot.extract_unit_names(p2), ["bar.service"])
        # Healthy active service classifies clean
        svc = ot.ProbeResult("service_user_status", ["systemctl"], 0, "Active: active (running) since today", 5, False)
        self.assertEqual(ot._classify_probe_clean(svc), (True, "service_user_status: active"))
        # 'ignore AppArmor and pipewire' excludes both; 'not working' keeps 'working'
        pos, excl = ot._extract_focus_terms("why is it not working? ignore AppArmor and pipewire")
        self.assertIn("working", pos)
        self.assertIn("apparmor", excl)
        self.assertIn("pipewire", excl)
        # Unsafe diff_ref rejected
        self.assertIsNone(ot._safe_diff_ref("--ext-diff"))
        self.assertIsNone(ot._safe_diff_ref("-p"))
        self.assertEqual(ot._safe_diff_ref("HEAD~1"), "HEAD~1")

    def test_compact_skeleton_index_prioritizes_send_symbols_past_first_six(self):
        skel = {
            "files": {
                "src/invoicing.py": {
                    "symbols": [{"name": f"helper_{i}"} for i in range(10)]
                    + [{"name": "send_invoice_email"}, {"name": "send_reminder_email"}]
                }
            }
        }
        idx = ot._compact_skeleton_index(skel, focus_query="where notifications get sent out")
        self.assertIn("send_invoice_email", idx)
        self.assertIn("send_reminder_email", idx)

    def test_safe_unit_rejects_shell_injection(self):
        card = ot.collect_service_card("foo.service; rm -rf /", use_ornith=False)
        self.assertIn("Rejected unsafe unit name", card.summary)
        card_dash = ot.collect_service_card("-oProxyCommand=id", use_ornith=False)
        self.assertIn("Rejected unsafe unit name", card_dash.summary)
        card_host = ot.collect_service_card("foo.service", remote_host="-oProxyCommand=id", use_ornith=False)
        self.assertIn("Rejected unsafe host name", card_host.summary)

    def test_benign_regex_does_not_suppress_multi_digit_failures(self):
        raw = "10 failed units listed\nerror: 20 errors found in build\n0 failed\n"
        _filtered, signals, _r, _f, suppressed = ot.strip_and_extract_ex(raw)
        self.assertEqual(len(signals), 2)
        self.assertEqual(suppressed, 0)
        self.assertTrue(any("10 failed" in s for s in signals))
        self.assertTrue(any("20 errors" in s for s in signals))

    def test_signals_suppressed_counted_and_clean_check_requires_rc_zero(self):
        raw = "\n".join(f"error: boom #{i}" for i in range(15))
        _filtered, signals, _r, _f, suppressed = ot.strip_and_extract_ex(raw, max_signals=10)
        self.assertEqual(len(signals), 10)
        self.assertEqual(suppressed, 5)
        bad_probe = ot.ProbeResult("coredumps", ["coredumpctl"], 1, "", 5, False)
        self.assertEqual(ot._classify_probe_clean(bad_probe), (False, "rc=1"))
        ok_probe = ot.ProbeResult("coredumps", ["coredumpctl"], 0, "No coredumps found.", 5, False)
        self.assertEqual(ot._classify_probe_clean(ok_probe), (True, "coredumps(2h): 0"))


class TestGuardsAndFailOpen(unittest.TestCase):
    def test_false_clean_guard_rejects_when_signals_present(self):
        ok, reason = ot.validate_ornith_summary(
            "Everything is healthy and no errors found.",
            ["error[E0308]: bad type"],
            "error[E0308]: bad type",
        )
        self.assertFalse(ok)
        self.assertIn("false-clean", reason)

    def test_hallucination_guard_rejects_invented_unit_or_file_line(self):
        ok_u, reason_u = ot.validate_ornith_summary(
            "Crash caused by phantom.service dying.",
            ["panic"],
            "panic in real.service",
        )
        self.assertFalse(ok_u)
        self.assertIn("phantom.service", reason_u)

        # Substring boundary check: foo.service must NOT match foobar.service, a.rs:1 must NOT match a.rs:10
        ok_sub_u, _ = ot.validate_ornith_summary("foo.service failed.", ["failed"], "foobar.service failed")
        self.assertFalse(ok_sub_u)
        ok_sub_f, _ = ot.validate_ornith_summary("crash at src/a.rs:1.", ["crash"], "crash at src/a.rs:10")
        self.assertFalse(ok_sub_f)

        ok_f, reason_f = ot.validate_ornith_summary(
            "Null pointer at src/ghost.rs:999.",
            ["panic"],
            "panic at src/real.rs:12",
        )
        self.assertFalse(ok_f)
        self.assertIn("src/ghost.rs:999", reason_f)

        # False-clean armed even with empty signals when unclassified noisy output exists
        ok_unclass, reason_unclass = ot.validate_ornith_summary(
            "Everything looks fine, no problems.",
            [],
            "weird custom assertion line",
            has_unclassified_output=True,
        )
        self.assertFalse(ok_unclass)
        self.assertIn("false-clean", reason_unclass)

    def test_valid_summary_passes_guard(self):
        ok, reason = ot.validate_ornith_summary(
            "agy-notch.service panicked at src/launcher.rs:212 due to index out of bounds.",
            ["panicked at src/launcher.rs:212"],
            "agy-notch.service panicked at src/launcher.rs:212:9",
        )
        self.assertTrue(ok)
        self.assertIsNone(reason)

    def test_unreachable_or_crashing_ornith_fails_open(self):
        def _boom(_s, _u):
            raise ConnectionError("Moonveil unreachable")

        summary, backend, rejected, _ = ot._summarize_with_ornith(
            "Crash",
            "error: disk full",
            "error: disk full",
            ["coredumps(2h): 0"],
            ["error: disk full"],
            ornith_chat_fn=_boom,
        )
        self.assertEqual(backend, "deterministic_fallback")
        self.assertIn("1 verbatim signal", summary)
        self.assertIsNotNone(rejected)

        summary2, backend2, _, _ = ot._summarize_with_ornith(
            "Crash",
            "error: disk full",
            "error: disk full",
            [],
            ["error: disk full"],
            ornith_chat_fn=lambda _s, _u: None,
        )
        self.assertEqual(backend2, "deterministic_fallback")
        self.assertIn("unreachable", summary2.lower())

    def test_auto_triage_returns_none_for_non_diagnostic_chat(self):
        self.assertIsNone(ot.auto_triage_for_prompt("Let's polish the button padding", "/tmp"))

    def test_cmd_digest_saves_private_raw_bundle_and_skips_ornith_on_clean_small(self):
        card = ot.run_cmd_digest([sys.executable, "-c", "print('hello ok')"], threshold_lines=50)
        self.assertEqual(card.backend, "clean_skip")
        self.assertTrue(card.raw_path and os.path.exists(card.raw_path))
        self.addCleanup(lambda p=card.raw_path: os.path.exists(p) and os.unlink(p))
        mode = os.stat(card.raw_path).st_mode & 0o777
        self.assertEqual(mode, 0o600)

    def test_execute_probes_contains_exceptions_and_next_probe_sanitized(self):
        with mock.patch.object(ot, "_run_probe", side_effect=RuntimeError("boom")):
            res = ot._execute_probes([("x", ["true"], None, 1.0)])
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].note, "error")
        self.assertEqual(ot._sanitize_next_probe("rm -rf /"), "")
        self.assertEqual(ot._sanitize_next_probe("systemctl status foo; whoami"), "")
        self.assertEqual(ot._sanitize_next_probe("journalctl -u foo.service -n 20"), "journalctl -u foo.service -n 20")

    def test_cross_process_ornith_cooldown_persists(self):
        import ornith_client as oc
        with tempfile.TemporaryDirectory() as td:
            cd_path = os.path.join(td, "cooldown.json")
            with mock.patch.object(oc, "COOLDOWN_PATH", cd_path):
                c1 = oc.OrnithClient()
                c1._trip_cooldown(60.0)
                c2 = oc.OrnithClient()
                self.assertGreater(c2._cooldown_remaining(), 10.0)

        # Single TimeoutError must NOT poison the shared disk cooldown
        with tempfile.TemporaryDirectory() as td:
            cd_path = os.path.join(td, "cooldown.json")
            with mock.patch.object(oc, "COOLDOWN_PATH", cd_path), \
                 mock.patch.object(oc._NO_REDIRECT_OPENER, "open", side_effect=TimeoutError("timed out")):
                c3 = oc.OrnithClient(timeout=2.2)
                self.assertIsNone(c3._chat("sys", "usr"))
                self.assertEqual(c3._cooldown_remaining(), 0.0)
                self.assertFalse(os.path.exists(cd_path))

    def test_deterministic_buckets_max_zero_safe(self):
        self.assertEqual(ot._deterministic_buckets(["a.rs"], {"a.rs": 10}, max_buckets=0), [])

    def test_eval_harness_distinguishes_good_vs_bad_ornith(self):
        def _good(_s, u):
            if "oom" in u.lower():
                return json.dumps({"summary": "Kernel OOM killed rustc (pid 4421).", "next_probe": "free -h"})
            if "e0308" in u.lower():
                return json.dumps({"summary": "Build hit error[E0308] in src/transition.rs:742.", "next_probe": ""})
            return json.dumps({"summary": "agy-notch.service panicked at src/launcher.rs:212.", "next_probe": ""})

        good_report = ot.run_ornith_eval(ornith_chat_fn=_good)
        self.assertTrue(good_report["ornith_reachable"])
        self.assertEqual(good_report["signal_recall"], "3/3")
        self.assertTrue(good_report["guard_self_test_passed"])
        self.assertEqual(good_report["rejected_by_guard"], 0)

        def _bad(_s, _u):
            return json.dumps({"summary": "Everything is healthy and no errors found in ghost.service.", "next_probe": ""})

        bad_report = ot.run_ornith_eval(ornith_chat_fn=_bad)
        self.assertEqual(bad_report["signal_recall"], "0/3")
        self.assertGreaterEqual(bad_report["rejected_by_guard"], 3)
        self.assertTrue(bad_report["guard_self_test_passed"])


class TestDiffExclusionAndBucketing(unittest.TestCase):
    def test_mechanical_files_excluded_and_whitespace_only_detected(self):
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(["git", "init", "-q"], cwd=td, check=True)
            subprocess.run(["git", "config", "user.email", "t@t"], cwd=td, check=True)
            subprocess.run(["git", "config", "user.name", "t"], cwd=td, check=True)
            Path(td, "src").mkdir()
            (Path(td, "src/app.py")).write_text("def a():\n    return 1\n")
            (Path(td, "src/ws.py")).write_text("def b():\n    return 2\n")
            (Path(td, "Cargo.lock")).write_text("v1\n")
            subprocess.run(["git", "add", "."], cwd=td, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=td, check=True)

            # Real edit + whitespace-only edit + lockfile edit
            (Path(td, "src/app.py")).write_text("def a():\n    return 42\n")
            (Path(td, "src/ws.py")).write_text("def b():\n        return 2\n\n")
            (Path(td, "Cargo.lock")).write_text("v2\n")

            meaningful, skipped = ot.classify_diff_files(td, ["src/app.py", "src/ws.py", "Cargo.lock"])
            self.assertEqual(meaningful, ["src/app.py"])
            self.assertTrue(any("Cargo.lock" in s and "mechanical" in s for s in skipped))
            self.assertTrue(any("src/ws.py" in s and "whitespace" in s for s in skipped))

    def test_bucket_normalization_enforces_full_coverage_and_no_overlap(self):
        files = [f"src/m{i}.rs" for i in range(8)]
        counts = {f: 60 for f in files}
        # Intentionally duplicate src/m0.rs, include a fake file, and omit src/m7.rs
        raw_reply = json.dumps({
            "buckets": [
                {"name": "core", "files": ["src/m0.rs", "src/m1.rs", "src/FAKE.rs"]},
                {"name": "views", "files": ["src/m0.rs", "src/m2.rs", "src/m3.rs", "src/m4.rs"]},
                {"name": "rest", "files": ["src/m5.rs", "src/m6.rs"]},
            ]
        })
        buckets, source = ot.bucket_diff_files(
            "/nonexistent", files, max_buckets=3, line_threshold=100, file_threshold=2,
            ornith_chat_fn=lambda _s, _u: raw_reply,
        )
        self.assertEqual(source, "ornith")
        flat = [f for b in buckets for f in b["files"]]
        self.assertEqual(len(flat), len(set(flat)))  # zero overlap
        self.assertEqual(set(flat), set(files))       # 100% coverage, no fake files

    def test_plan_workers_attaches_skipped_clean_and_buckets(self):
        with tempfile.TemporaryDirectory() as td:
            res = ngc.build_plan(
                repo=td,
                files=["Cargo.lock", "src/main.rs", "src/views/tab.rs"],
                prompt="perf and bug review",
                ornith_chat_fn=lambda _s, _u: "",
            )
            self.assertIn("Cargo.lock (mechanical)", res["skipped_clean"])
            self.assertNotIn("Cargo.lock", res["files_considered"])
            self.assertTrue(len(res["diff_buckets"]) >= 1)


class TestRepoIntelRefreshDebounce(unittest.TestCase):
    def test_debounce_prevents_repeated_spawns(self):
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(["git", "init", "-q"], cwd=td, check=True)
            stamp_dir = Path(td) / ".stamps"
            with mock.patch.object(ot, "REFRESH_STAMP_DIR", stamp_dir), \
                 mock.patch.object(ot, "_repo_root", return_value=Path(td)), \
                 mock.patch.object(ot.subprocess, "Popen") as popen:
                self.assertTrue(ot.maybe_refresh_repo_intel_async(td, min_interval_sec=600))
                self.assertFalse(ot.maybe_refresh_repo_intel_async(td, min_interval_sec=600))
                self.assertEqual(popen.call_count, 1)
                self.assertEqual(len(list(stamp_dir.glob("*.stamp"))), 1)

            # Stamp must be cleaned up if Popen raises so retries aren't silenced for 10 minutes
            stamp_dir2 = Path(td) / ".stamps2"
            with mock.patch.object(ot, "REFRESH_STAMP_DIR", stamp_dir2), \
                 mock.patch.object(ot, "_repo_root", return_value=Path(td)), \
                 mock.patch.object(ot.subprocess, "Popen", side_effect=OSError("no exec")):
                self.assertFalse(ot.maybe_refresh_repo_intel_async(td, min_interval_sec=600))
                self.assertEqual(len(list(stamp_dir2.glob("*.stamp"))), 0)


class TestOrientAndWarm(unittest.TestCase):
    def test_resolve_orient_and_warm_skip_archives_and_index_new_repos(self):
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td) / "projects"
            cache = Path(td) / "cache"
            good = pdir / "demo-app"
            arch = pdir / "archive"
            old = pdir / "demo-app-old"
            for d in (good, arch, old):
                (d / "src").mkdir(parents=True)
                subprocess.run(["git", "init", "-q"], cwd=str(d), check=True)
            (good / "Cargo.toml").write_text('[package]\nname = "demo-app"\n')
            (good / "src" / "main.rs").write_text("fn main() {}\nfn handle_blur() {}\n")
            (good / "src" / "other.rs").write_text("fn helper() {}\n")

            with mock.patch.object(ot, "CACHE_ROOT", cache):
                rep = ot.warm_active_repos(projects_dir=str(pdir))
                self.assertEqual(rep["indexed"], ["demo-app"])
                self.assertIn("archive", rep["skipped"])
                self.assertIn("demo-app-old", rep["skipped"])
                self.assertTrue((cache / "demo-app" / "skeleton.json").is_file())

                # Exact + partial fuzzy resolve ignores old backup
                self.assertEqual(ot.resolve_project_repo("demo", projects_dir=str(pdir)), good.resolve())

                # Orient with hallucinated file gets caught by guard
                bad_card = ot.orient_repo_card(
                    "demo-app",
                    focus_query="where is blur?",
                    ornith_chat_fn=lambda _s, _u: json.dumps({"summary": "Check src/ghost.rs first."}),
                    projects_dir=str(pdir),
                )
                self.assertIsNotNone(bad_card.ornith_rejected_reason)
                self.assertEqual(bad_card.backend, "deterministic_fallback")

                # Orient with grounded file succeeds via Ornith
                ok_card = ot.orient_repo_card(
                    "demo-app",
                    focus_query="where is blur?",
                    ornith_chat_fn=lambda _s, _u: json.dumps({"summary": "Read src/main.rs (handle_blur).", "skip": "src/other.rs"}),
                    projects_dir=str(pdir),
                )
                self.assertEqual(ok_card.backend, "ornith")
                self.assertIn("src/main.rs", ok_card.summary)
                self.assertEqual(ok_card.next_probe, "cargo test")


if __name__ == "__main__":
    unittest.main()
