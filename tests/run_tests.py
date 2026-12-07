#!/usr/bin/env python3
from __future__ import annotations
import importlib.util
import os
import shutil
import stat
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TMP = Path(tempfile.mkdtemp(prefix="llama-autopilot-test-"))
os.environ["APPDATA" if os.name == "nt" else "XDG_CONFIG_HOME"] = str(TMP / "cfg")

spec = importlib.util.spec_from_file_location("llama_autopilot", ROOT / "llama_autopilot.py")
la = importlib.util.module_from_spec(spec)
sys.modules["llama_autopilot"] = la
assert spec.loader
spec.loader.exec_module(la)


def fake_binary() -> str:
    py = Path(__file__).with_name("fake_llama_server.py")
    if os.name == "nt":
        return str(Path(__file__).with_name("fake_llama_server.bat"))
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    return str(py)


def bad_fake_binary() -> str:
    py = Path(__file__).with_name("fake_bad_llama_server.py")
    if os.name == "nt":
        return str(Path(__file__).with_name("fake_bad_llama_server.bat"))
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    return str(py)


def fit_crash_binary() -> str:
    py = Path(__file__).with_name("fake_fit_crash_server.py")
    if os.name == "nt":
        return str(Path(__file__).with_name("fake_fit_crash_server.bat"))
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    return str(py)


def delayed_ready_binary() -> str:
    py = Path(__file__).with_name("fake_delayed_ready_server.py")
    if os.name == "nt":
        return str(Path(__file__).with_name("fake_delayed_ready_server.bat"))
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    return str(py)


def mtp_scaling_binary() -> str:
    py = Path(__file__).with_name("fake_mtp_scaling_server.py")
    if os.name == "nt":
        return str(Path(__file__).with_name("fake_mtp_scaling_server.bat"))
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    return str(py)


def mtp_mismatch_binary() -> str:
    py = Path(__file__).with_name("fake_mtp_mismatch_server.py")
    if os.name == "nt":
        return str(Path(__file__).with_name("fake_mtp_mismatch_server.bat"))
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    return str(py)


def capacity_binary() -> str:
    py = Path(__file__).with_name("fake_capacity_server.py")
    if os.name == "nt":
        return str(Path(__file__).with_name("fake_capacity_server.bat"))
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    return str(py)


def guardian_binary() -> str:
    py = Path(__file__).with_name("fake_guardian_server.py")
    if os.name == "nt":
        return str(Path(__file__).with_name("fake_guardian_server.bat"))
    py.chmod(py.stat().st_mode | stat.S_IEXEC)
    return str(py)


def fixture():
    la.CONFIG.set("autotune_first_use", False)
    la.CONFIG.set("context_autotune", False)
    la.CONFIG.set("guardian_enabled", False)
    model = la.ModelInfo(
        path=str(TMP / "Fake-MTP.gguf"), name="Fake MTP", arch="llama",
        size_bytes=8 * 1024**3, n_layer=32, n_embd=4096, n_head=32, n_head_kv=8,
        key_length=128, value_length=128, n_ctx_train=32768, n_ff=11008,
        n_vocab=32000, quant="Q8_0", layer_bytes=[250 * 1024**2] * 32,
        overhead_bytes=200 * 1024**2, mtp_layers=1, mtp_hint=True,
    )
    hw = la.Hardware(
        cpu_name="Test CPU", physical_cores=16, logical_cores=32,
        ram_total_mb=131072, ram_free_mb=120000,
        gpus=[la.Gpu(0, "GPU0", 24576, 24000, "cuda"),
              la.Gpu(1, "GPU1", 24576, 24000, "cuda")],
    )
    caps = la.probe_binary(fake_binary())
    flags = set(caps["flags"])
    caps["flash_attn"] = "--flash-attn" in flags
    caps["n_cpu_moe"] = False
    return model, hw, caps


def test_plan_and_command():
    model, hw, caps = fixture()
    plan = la.build_plan(model, hw, "sweetspot", caps=caps)
    assert plan.ngl >= model.n_layer
    assert plan.tensor_split == "0.500,0.500"
    tuned = la.apply_tuning_overrides(
        plan, model, hw,
        {"ubatch": 768, "tensor_split": "0.540,0.460", "mtp_draft": 2}, "test",
    )
    cmd = la.build_command(fake_binary(), model, tuned, 19080, caps)
    text = " ".join(cmd)
    assert "--tensor-split 0.540,0.460" in text
    assert "--spec-type draft-mtp" in text
    assert "--spec-draft-n-max 2" in text
    assert "-ub 768" in text

    # ROW-Split besitzt eine echte main-gpu-Semantik und muss bei gelerntem
    # Profil exakt reproduziert werden.
    caps_row = dict(caps)
    caps_row["flags"] = sorted(set(caps.get("flags") or []) | {"--split-mode", "--main-gpu"})
    row_plan = la.apply_tuning_overrides(
        la.build_plan(model, hw, "sweetspot", caps=caps_row), model, hw,
        {"split_mode": "row", "main_gpu": 0, "tensor_split": "0.540,0.460"}, "row-test",
    )
    row_text = " ".join(la.build_command(fake_binary(), model, row_plan, 19081, caps_row))
    assert "--split-mode row" in row_text
    assert "--main-gpu 0" in row_text


def test_tuner_end_to_end():
    model, hw, caps = fixture()
    la.STATE.model = model
    la.STATE.hardware = hw
    la.STATE.caps = caps
    la.STATE.plan = la.build_plan(model, hw, "sweetspot", caps=caps)
    la.CONFIG.set("profile", "sweetspot")
    la.CONFIG.set("manual", {})
    la.CONFIG.set("extra_args", "")
    la.CONFIG.set("autotune_apply", True)
    la.TUNER._run(True)
    snap = la.TUNER.snapshot()
    assert snap["state"] == "done", snap
    # Der Fake-Server ist absichtlich so gebaut, dass die Kombination gewinnt.
    assert snap["best"]["decode_tps"] >= 29.0, snap["best"]
    ov = snap["best"]["overrides"]
    assert ov["ubatch"] == 768
    assert ov["tensor_split"] == "0.540,0.460"
    assert ov["mtp_draft"] == 2
    learned = la.STATE.replan()
    assert learned.learned
    assert learned.ubatch == 768
    assert learned.tensor_split == "0.540,0.460"
    assert learned.mtp_draft == 2



def test_cuda_arch_hint():
    archs = la._parse_cuda_archs("CUDA : ARCHS = 610;750;860 | USE_GRAPHS = 1")
    assert archs == [610, 750, 860], archs
    assert la.cuda_arch_compatibility({"cuda_archs": archs}, {"compute_caps": ["7.5"]}) == "likely"
    assert la.cuda_arch_compatibility({"cuda_archs": [610]}, {"compute_caps": ["7.5"]}) == "mismatch"


def test_cuda_failure_classification():
    d = la.classify_runtime_failure("CUDA error: the provided PTX was compiled with an unsupported toolchain.")
    assert d["kind"] == "cuda_ptx_toolchain", d
    assert "PTX" in d["message"]


def test_cuda_binary_failover():
    model, hw, _ = fixture()
    bad = bad_fake_binary()
    good = fake_binary()
    la.CONFIG.set("binary_failures", {})
    la.CONFIG.set("manual", {})
    la.CONFIG.set("extra_args", "")
    port = la.free_port(19180)
    la.CONFIG.set("port", port)
    la.STATE.model = model
    la.STATE.hardware = hw
    la.STATE.nvidia_info = {"available": True, "driver": "TEST", "cuda_api": "TEST", "compute_caps": ["7.5"]}
    la.STATE.binaries = [
        {"path": bad, "version": "", "score": 100, "failure": None},
        {"path": good, "version": "", "score": 90, "failure": None},
    ]
    la.STATE.select_binary(bad, persist=False)
    la.STATE.plan = la.build_plan(model, hw, "sweetspot", caps=la.STATE.caps)
    original_refresh = la.STATE.refresh_hardware
    la.STATE.refresh_hardware = lambda: hw
    try:
        res = la.start_server_flow()
        assert res["ok"], res
        deadline = __import__("time").time() + 12
        while __import__("time").time() < deadline:
            if la.SERVER.state == "ready":
                break
            __import__("time").sleep(0.1)
        assert la.SERVER.state == "ready", (la.SERVER.state, la.SERVER.message, la.SERVER.logs_since(0))
        assert la.STATE.caps["path"] == good, la.STATE.caps
        assert la.known_binary_failure(bad, hw), "bad binary should be remembered"
    finally:
        la.SERVER.stop()
        la.STATE.refresh_hardware = original_refresh


def test_fit_crash_recovery_and_persistent_log():
    model, hw, _ = fixture()
    binary = fit_crash_binary()
    la.CONFIG.set("binary_failures", {})
    la.CONFIG.set("manual", {})
    la.CONFIG.set("extra_args", "")
    port = la.free_port(19220)
    la.CONFIG.set("port", port)
    la.STATE.model = model
    la.STATE.hardware = hw
    la.STATE.nvidia_info = {"available": True, "driver": "TEST", "cuda_api": "TEST", "compute_caps": ["7.5"]}
    la.STATE.binaries = [{"path": binary, "version": "", "score": 100, "failure": None}]
    la.STATE.select_binary(binary, persist=False)
    la.STATE.plan = la.build_plan(model, hw, "sweetspot", caps=la.STATE.caps)
    original_refresh = la.STATE.refresh_hardware
    la.STATE.refresh_hardware = lambda: hw
    try:
        res = la.start_server_flow()
        assert res["ok"], res
        deadline = __import__("time").time() + 10
        while __import__("time").time() < deadline:
            if la.SERVER.state == "ready":
                break
            __import__("time").sleep(0.1)
        assert la.SERVER.state == "ready", (la.SERVER.state, la.SERVER.message, la.SERVER.logs_since(0))
        text = "\n".join(x["text"] for x in la.SERVER.logs_since(0))
        assert "--fit off" in text, text
        assert la.SERVER.log_path and Path(la.SERVER.log_path).exists(), la.SERVER.log_path
        disk = Path(la.SERVER.log_path).read_text(encoding="utf-8")
        assert "fitting params to device memory" in disk
        assert "--fit off" in disk
    finally:
        la.SERVER.stop()
        la.STATE.refresh_hardware = original_refresh



def test_tuner_autostops_running_server():
    model, hw, caps = fixture()
    la.CONFIG.set("binary_failures", {})
    la.CONFIG.set("manual", {})
    la.CONFIG.set("extra_args", "")
    la.CONFIG.set("autotune_apply", True)
    port = la.free_port(19320)
    la.CONFIG.set("port", port)
    la.STATE.model = model
    la.STATE.hardware = hw
    la.STATE.nvidia_info = {"available": True, "driver": "TEST", "cuda_api": "TEST", "compute_caps": ["7.5"]}
    la.STATE.binaries = [{"path": fake_binary(), "version": "", "score": 100, "failure": None}]
    la.STATE.select_binary(fake_binary(), persist=False)
    la.STATE.plan = la.build_plan(model, hw, "sweetspot", caps=la.STATE.caps)
    original_refresh = la.STATE.refresh_hardware
    la.STATE.refresh_hardware = lambda: hw
    try:
        res = la.start_server_flow()
        assert res["ok"], res
        import time
        deadline = time.time() + 10
        while time.time() < deadline and la.SERVER.state != "ready":
            time.sleep(0.05)
        assert la.SERVER.state == "ready", (la.SERVER.state, la.SERVER.message)
        ok, msg = la.TUNER.start(deep=False)
        assert ok, msg
        deadline = time.time() + 30
        while time.time() < deadline and la.TUNER.is_busy():
            time.sleep(0.05)
        snap = la.TUNER.snapshot()
        assert snap["state"] == "done", snap
        assert not la.SERVER.is_running(), "normal server must be stopped before tuning"
    finally:
        la.SERVER.stop()
        la.STATE.refresh_hardware = original_refresh



def test_tuner_waits_for_model_health_not_just_tcp_port():
    model, hw, _ = fixture()
    la.CONFIG.set("binary_failures", {})
    la.CONFIG.set("binary_quirks", {})
    la.CONFIG.set("manual", {})
    la.CONFIG.set("extra_args", "")
    la.STATE.model = model
    la.STATE.hardware = hw
    la.STATE.nvidia_info = {"available": True, "driver": "TESTREADY", "cuda_api": "TEST", "compute_caps": ["7.5"]}
    la.STATE.binaries = [{"path": delayed_ready_binary(), "version": "", "score": 100, "failure": None}]
    la.STATE.select_binary(delayed_ready_binary(), persist=False)
    la.STATE.plan = la.build_plan(model, hw, "sweetspot", caps=la.STATE.caps)
    t0 = __import__("time").time()
    res = la.TUNER._measure(la.TuneCandidate("Delayed-Ready", {}), repeats=2)
    elapsed = __import__("time").time() - t0
    assert res["ok"], res
    assert elapsed >= 1.2, elapsed  # must actually wait through the HTTP-503 loading phase
    assert res["decode_tps"] >= 24.0, res


def test_tuner_reuses_and_learns_fit_off():
    model, hw, _ = fixture()
    la.CONFIG.set("binary_failures", {})
    la.CONFIG.set("binary_quirks", {})
    la.CONFIG.set("manual", {})
    la.CONFIG.set("extra_args", "")
    la.STATE.model = model
    la.STATE.hardware = hw
    la.STATE.nvidia_info = {"available": True, "driver": "TESTFIT", "cuda_api": "TEST", "compute_caps": ["7.5"]}
    la.STATE.binaries = [{"path": fit_crash_binary(), "version": "", "score": 100, "failure": None}]
    la.STATE.select_binary(fit_crash_binary(), persist=False)
    la.STATE.plan = la.build_plan(model, hw, "sweetspot", caps=la.STATE.caps)

    # Ohne vorher gelerntes Quirk muss bereits der erste Tuning-Kandidat den
    # Fit-Crash erkennen, einmal mit --fit off neu starten und danach messbar sein.
    cand = la.TuneCandidate("Fit-Recovery", {})
    res = la.TUNER._measure(cand, repeats=2)
    assert res["ok"], res
    quirks = la.known_binary_quirks(fit_crash_binary(), hw)
    assert quirks.get("fit_off") is True, quirks

    # Ein zweiter Kandidat muss den gespeicherten Workaround direkt anwenden.
    res2 = la.TUNER._measure(la.TuneCandidate("Fit-Reuse", {"ubatch": 256}), repeats=2)
    assert res2["ok"], res2



def test_model_fingerprint_is_path_independent():
    a = TMP / "copyA.gguf"; b = TMP / "nested" / "copyB.gguf"
    b.parent.mkdir(parents=True, exist_ok=True)
    payload = (b"GGUF-SAMPLE-" * 50000) + b"END"
    a.write_bytes(payload); b.write_bytes(payload)
    common = dict(name="Same Model", arch="qwen35", size_bytes=len(payload), n_layer=64,
                  n_ctx_train=262144, quant="Q8_0", mtp_layers=1, mtp_hint=True)
    ma = la.ModelInfo(path=str(a), **common)
    mb = la.ModelInfo(path=str(b), **common)
    assert la.model_fingerprint(ma) == la.model_fingerprint(mb)


def test_legacy_profile_migrates():
    model, hw, caps = fixture()
    profile = "legacy-migrate-test"
    old = la.legacy_tuning_key_v12(model, hw, caps, profile)
    new = la.tuning_key(model, hw, caps, profile)
    la.TUNING_PROFILES.delete(old); la.TUNING_PROFILES.delete(new)
    la.TUNING_PROFILES.put(old, {"created_at": 1, "profile": profile,
                                 "overrides": {"ubatch": 256, "mtp_draft": 3},
                                 "decode_tps": 32.2})
    got = la.TUNING_PROFILES.get_current(model, hw, caps, profile)
    assert got and got["overrides"]["mtp_draft"] == 3, got
    assert la.TUNING_PROFILES.get(new), "migrated v1.3 key missing"


def test_mtp_adaptive_extension_and_joint_refinement():
    model, hw, _ = fixture()
    caps = la.probe_binary(mtp_scaling_binary())
    flags = set(caps["flags"]); caps["flash_attn"] = "--flash-attn" in flags
    la.STATE.model = la.ModelInfo(**{**model.__dict__, "path": str(TMP / "Scaling-MTP.gguf"), "name": "Scaling MTP"})
    la.STATE.hardware = hw; la.STATE.caps = caps
    la.STATE.plan = la.build_plan(la.STATE.model, hw, "sweetspot", caps=caps)
    la.CONFIG.set("profile", "mtp-adaptive-test"); la.CONFIG.set("manual", {}); la.CONFIG.set("extra_args", "")
    la.TUNER._run(True)
    snap = la.TUNER.snapshot()
    assert snap["state"] == "done", snap
    ov = snap["best"]["overrides"]
    assert ov.get("mtp_draft") == 8, ov
    assert float(ov.get("mtp_p_min") or 0) >= 0.79, ov
    assert snap["best"]["decode_tps"] >= 38.0, snap["best"]


def test_mtp_output_mismatch_is_not_selected():
    model, hw, _ = fixture()
    model = la.ModelInfo(**{**model.__dict__, "path": str(TMP / "Mismatch-MTP.gguf"), "name": "Mismatch MTP"})
    caps = la.probe_binary(mtp_mismatch_binary())
    flags = set(caps["flags"]); caps["flash_attn"] = "--flash-attn" in flags
    la.STATE.model = model; la.STATE.hardware = hw; la.STATE.caps = caps
    la.STATE.plan = la.build_plan(model, hw, "sweetspot", caps=caps)
    la.CONFIG.set("profile", "mtp-mismatch-test"); la.CONFIG.set("manual", {}); la.CONFIG.set("extra_args", "")
    la.TUNER._run(True)
    snap = la.TUNER.snapshot()
    assert snap["state"] == "done", snap
    assert int((snap["best"].get("overrides") or {}).get("mtp_draft", 0) or 0) == 0, snap["best"]
    rejected = [r for r in snap["best"]["results"] if int((r.get("overrides") or {}).get("mtp_draft", 0) or 0) > 0]
    assert rejected and all(r.get("selectable") is False for r in rejected), rejected


def test_auto_first_use_tunes_stores_starts_and_reuses():
    model, hw, _ = fixture()
    model = la.ModelInfo(**{**model.__dict__, "path": str(TMP / "Auto-First-MTP.gguf"),
                            "name": "Auto First MTP", "size_bytes": model.size_bytes + 12345})
    binary = fake_binary(); caps = la.probe_binary(binary)
    la.CONFIG.set("profile", "auto-first-test")
    la.CONFIG.set("manual", {}); la.CONFIG.set("extra_args", "")
    la.CONFIG.set("autotune_apply", True); la.CONFIG.set("autotune_first_use", True)
    la.CONFIG.set("binary_failures", {}); la.CONFIG.set("binary_quirks", {})
    la.CONFIG.set("port", la.free_port(19420))
    la.STATE.model = model; la.STATE.hardware = hw
    la.STATE.nvidia_info = {"available": True, "driver": "TESTAUTO", "cuda_api": "TEST", "compute_caps": ["7.5"]}
    la.STATE.binaries = [{"path": binary, "version": "", "score": 100, "failure": None}]
    la.STATE.select_binary(binary, persist=False)
    la.STATE.plan = la.build_plan(model, hw, "sweetspot", caps=la.STATE.caps)
    key = la.tuning_key(model, hw, la.STATE.caps, "auto-first-test")
    la.TUNING_PROFILES.delete(key)
    original_refresh = la.STATE.refresh_hardware
    la.STATE.refresh_hardware = lambda: hw
    try:
        first = la.start_server_flow()
        assert first.get("ok") and first.get("auto_tuning"), first
        import time
        deadline = time.time() + 45
        while time.time() < deadline:
            if not la.TUNER.is_busy() and la.SERVER.state == "ready": break
            time.sleep(0.05)
        assert la.SERVER.state == "ready", (la.TUNER.snapshot(), la.SERVER.state, la.SERVER.message)
        learned = la.TUNING_PROFILES.get_current(model, hw, la.STATE.caps, "auto-first-test")
        assert learned and learned.get("overrides"), learned
        la.SERVER.stop()
        second = la.start_server_flow()
        assert second.get("ok") and not second.get("auto_tuning"), second
        deadline = time.time() + 10
        while time.time() < deadline and la.SERVER.state != "ready": time.sleep(0.05)
        assert la.SERVER.state == "ready", (la.SERVER.state, la.SERVER.message)
        assert la.STATE.plan.learned, la.STATE.plan
    finally:
        la.SERVER.stop(); la.STATE.refresh_hardware = original_refresh


def test_flash_off_is_restored_explicitly():
    model, hw, caps = fixture()
    caps = dict(caps)
    flags = set(caps.get("flags") or [])
    flags.add("--flash-attn")
    caps["flags"] = sorted(flags)
    caps["flash_attn_value"] = True
    plan = la.build_plan(model, hw, "sweetspot", caps=caps)
    tuned = la.apply_tuning_overrides(plan, model, hw, {"flash_attn": False}, "flash-test")
    cmd = la.build_command(fake_binary(), model, tuned, 19090, caps)
    text = " ".join(cmd)
    assert "--flash-attn off" in text, text


def test_capacity_recovery_finds_stable_moe_socket():
    base_model, hw, _ = fixture()
    model = la.ModelInfo(**{**base_model.__dict__,
        "path": str(TMP / "Capacity-MoE.gguf"), "name": "Capacity MoE",
        "arch": "qwen35moe", "n_layer": 48, "n_expert": 256, "n_expert_used": 8,
        "expert_bytes": [1500 * 1024**2] * 48,
        "layer_bytes": [900 * 1024**2] * 48, "size_bytes": 69 * 1024**3,
        "mtp_hint": False, "mtp_layers": 0})
    binary = capacity_binary(); caps = la.probe_binary(binary)
    flags = set(caps.get("flags") or []); caps["flash_attn"] = "--flash-attn" in flags; caps["n_cpu_moe"] = True
    la.STATE.model = model; la.STATE.hardware = hw; la.STATE.caps = caps
    la.STATE.plan = la.build_plan(model, hw, "sweetspot", caps=caps)
    # Erzwinge genau den realen Grenzfall: heuristischer Plan mit 20 CPU-MoE-Layern.
    la.STATE.plan.n_cpu_moe = 20
    la.CONFIG.set("profile", "capacity-recovery-test"); la.CONFIG.set("manual", {}); la.CONFIG.set("extra_args", "")
    la.TUNER._run(False)
    snap = la.TUNER.snapshot()
    assert snap["state"] == "done", snap
    ov = snap["best"].get("overrides") or {}
    assert int(ov.get("n_cpu_moe", 0) or 0) >= 22 or int(ov.get("ubatch", 9999) or 9999) <= 256, ov
    assert snap["best"].get("original_plan_load_failed") is True, snap["best"]


def test_profile_keeps_original_baseline_and_winner_provenance():
    model, hw, caps = fixture()
    la.STATE.model = model; la.STATE.hardware = hw; la.STATE.caps = caps
    la.STATE.plan = la.build_plan(model, hw, "sweetspot", caps=caps)
    la.CONFIG.set("profile", "baseline-provenance-test"); la.CONFIG.set("manual", {}); la.CONFIG.set("extra_args", "")
    key = la.tuning_key(model, hw, caps, "baseline-provenance-test")
    la.TUNING_PROFILES.put(key, {"created_at": 1, "profile": "baseline-provenance-test",
        "overrides": {"ubatch": 512}, "decode_tps": 20.0, "baseline_tps": 17.0,
        "original_baseline_tps": 15.0, "model_fingerprint": la.model_fingerprint(model),
        "hardware_fingerprint": la.hardware_fingerprint(hw), "build_fingerprint": la.build_fingerprint(caps)})
    la.TUNER._run(False)
    snap = la.TUNER.snapshot()
    assert snap["state"] == "done", snap
    assert abs(float(snap["best"].get("original_baseline_tps")) - 15.0) < 0.001, snap["best"]
    assert snap["best"].get("winner_label"), snap["best"]
    assert snap["best"].get("tuning_schema") == 4, snap["best"]



def test_legacy_single_profile_does_not_fake_a_context_curve():
    import time
    model, hw, caps = fixture()
    profile="legacy-curve-test"
    key=la.tuning_key(model,hw,caps,profile)
    la.TUNING_PROFILES.put(key,{"created_at":time.time(),"profile":profile,"tuning_schema":3,
      "overrides":{"ctx":32768,"ubatch":192},"decode_tps":35.0,
      "model_fingerprint":la.model_fingerprint(model),"hardware_fingerprint":la.hardware_fingerprint(hw),
      "build_fingerprint":la.build_fingerprint(caps)})
    assert la.TUNING_PROFILES.context_profiles(model,hw,caps,profile) == []
    seed=la.TUNING_PROFILES.nearest_context_seed(model,hw,caps,profile,65536)
    assert seed and int(seed["overrides"]["ctx"]) == 32768


def test_context_profiles_are_keyed_and_selected_by_required_size():
    model, hw, caps = fixture()
    la.STATE.model=model; la.STATE.hardware=hw; la.STATE.caps=caps
    la.STATE.plan=la.build_plan(model,hw,"sweetspot",caps=caps)
    la.CONFIG.set("profile","context-key-test"); la.CONFIG.set("manual",{}); la.CONFIG.set("extra_args","")
    la.TUNER._run(False, target_ctx=8192, context_curve=True)
    assert la.TUNER.snapshot()["state"] == "done", la.TUNER.snapshot()
    la.TUNER._run(False, target_ctx=16384, context_curve=True)
    assert la.TUNER.snapshot()["state"] == "done", la.TUNER.snapshot()
    p8=la.TUNING_PROFILES.get_context_current(model,hw,caps,"context-key-test",8192)
    p16=la.TUNING_PROFILES.get_context_current(model,hw,caps,"context-key-test",16384)
    assert p8 and p16
    assert int(p8["context_size"]) == 8192 and int(p16["context_size"]) == 16384
    chosen=la.TUNING_PROFILES.best_for_required_context(model,hw,caps,"context-key-test",9000)
    assert int(chosen["context_size"]) == 16384, chosen


def test_default_start_uses_largest_measured_context_without_retune():
    import time
    model, hw, caps = fixture()
    profile = "max-context-start-test"
    la.CONFIG.set("profile", profile)
    la.CONFIG.set("manual", {})
    la.CONFIG.set("autotune_apply", True)
    la.CONFIG.set("start_context_policy", "max_confirmed")
    mf = la.model_fingerprint(model); hf = la.hardware_fingerprint(hw); bf = la.build_fingerprint(caps)
    for ctx, tps, ub in ((32768, 42.5, 384), (262144, 40.0, 192)):
        key = la.context_tuning_key(model, hw, caps, profile, ctx)
        la.TUNING_PROFILES.put(key, {
            "created_at": time.time(), "profile": profile, "context_size": ctx, "tuning_schema": 4,
            "overrides": {"ctx": ctx, "ubatch": ub, "batch": 2048}, "decode_tps": tps,
            "model_fingerprint": mf, "hardware_fingerprint": hf, "build_fingerprint": bf,
        })
    la.STATE.model = model; la.STATE.hardware = hw; la.STATE.caps = caps
    plan = la.STATE.replan()
    assert plan is not None
    assert int(plan.ctx) == 262144, plan.to_dict()
    assert int(plan.ubatch) == 192, plan.to_dict()
    cmd = " ".join(la.STATE.command(19091))
    assert "-c 262144" in cmd, cmd
    assert "-ub 192" in cmd, cmd


def test_runtime_output_reserve_learns_from_real_answer_lengths():
    import time
    model, hw, caps = fixture()
    profile="reserve-learn-test"
    key=la.context_tuning_key(model,hw,caps,profile,32768)
    la.TUNING_PROFILES.put(key,{"created_at":time.time(),"profile":profile,"context_size":32768,"tuning_schema":4,
      "overrides":{"ctx":32768},"decode_tps":20.0,"model_fingerprint":la.model_fingerprint(model),
      "hardware_fingerprint":la.hardware_fingerprint(hw),"build_fingerprint":la.build_fingerprint(caps),
      "runtime_samples":[{"output_tokens":9000},{"output_tokens":10000},{"output_tokens":11000},{"output_tokens":12000}]})
    learned=la.TUNING_PROFILES.adaptive_output_reserve(model,hw,caps,profile,8192)
    assert learned > 12000, learned


def test_guardian_removes_max_tokens_and_records_runtime():
    import urllib.request, json, time
    model, hw, _ = fixture()
    binary=guardian_binary(); caps=la.probe_binary(binary)
    flags=set(caps.get("flags") or []); caps["flash_attn"]="--flash-attn" in flags; caps["n_cpu_moe"]=False
    la.STATE.model=model; la.STATE.hardware=hw; la.STATE.caps=caps
    la.CONFIG.set("profile","guardian-test"); la.CONFIG.set("manual",{}); la.CONFIG.set("extra_args","")
    la.CONFIG.set("guardian_enabled",True); la.CONFIG.set("guardian_unlimited_output",True)
    la.CONFIG.set("runtime_optimizer",True); la.CONFIG.set("autotune_first_use",False); la.CONFIG.set("context_autotune",False)
    # Seed a context profile so runtime timings have a target record.
    plan=la.build_plan(model,hw,"sweetspot",caps=caps); plan.ctx=32768; la.STATE.plan=plan
    key=la.context_tuning_key(model,hw,caps,"guardian-test",32768)
    la.TUNING_PROFILES.put(key,{"created_at":time.time(),"profile":"guardian-test","context_size":32768,
      "overrides":{"ctx":32768},"decode_tps":20.0,"model_fingerprint":la.model_fingerprint(model),
      "hardware_fingerprint":la.hardware_fingerprint(hw),"build_fingerprint":la.build_fingerprint(caps)})
    public=la.free_port(19600); la.CONFIG.set("port",public)
    orig=la.STATE.refresh_hardware; la.STATE.refresh_hardware=lambda: hw
    try:
      res=la.start_server_flow(skip_auto_tune=True); assert res["ok"],res
      deadline=time.time()+10
      while time.time()<deadline and la.SERVER.state!="ready": time.sleep(0.05)
      assert la.SERVER.state=="ready",(la.SERVER.state,la.SERVER.message)
      body=json.dumps({"model":"Fake","messages":[{"role":"user","content":"lang"}],"max_tokens":3,"stream":False}).encode()
      req=urllib.request.Request(f"http://127.0.0.1:{public}/v1/chat/completions",data=body,method="POST",headers={"Content-Type":"application/json"})
      with urllib.request.urlopen(req,timeout=20) as r: obj=json.loads(r.read().decode())
      assert obj["seen_max_tokens"] == -1, obj
      assert obj["choices"][0]["finish_reason"] == "stop", obj
      prof=la.TUNING_PROFILES.get_context_current(model,hw,caps,"guardian-test",32768)
      assert prof.get("runtime_samples"), prof
    finally:
      la.SERVER.stop(); la.GUARDIAN.stop(); la.STATE.refresh_hardware=orig


def test_guardian_auto_continues_truncated_chat_without_silent_cut():
    import urllib.request, json, time
    model, hw, _ = fixture()
    binary=guardian_binary(); caps=la.probe_binary(binary)
    flags=set(caps.get("flags") or []); caps["flash_attn"]="--flash-attn" in flags; caps["n_cpu_moe"]=False
    la.STATE.model=model; la.STATE.hardware=hw; la.STATE.caps=caps
    la.CONFIG.set("profile","guardian-cont-test"); la.CONFIG.set("manual",{}); la.CONFIG.set("extra_args","")
    la.CONFIG.set("guardian_enabled",True); la.CONFIG.set("guardian_unlimited_output",True)
    la.CONFIG.set("runtime_optimizer",True); la.CONFIG.set("autotune_first_use",False); la.CONFIG.set("context_autotune",False)
    plan=la.build_plan(model,hw,"sweetspot",caps=caps); plan.ctx=32768; la.STATE.plan=plan
    key=la.context_tuning_key(model,hw,caps,"guardian-cont-test",32768)
    la.TUNING_PROFILES.put(key,{"created_at":time.time(),"profile":"guardian-cont-test","context_size":32768,
      "overrides":{"ctx":32768},"decode_tps":20.0,"model_fingerprint":la.model_fingerprint(model),
      "hardware_fingerprint":la.hardware_fingerprint(hw),"build_fingerprint":la.build_fingerprint(caps)})
    public=la.free_port(19700); la.CONFIG.set("port",public)
    orig=la.STATE.refresh_hardware; la.STATE.refresh_hardware=lambda: hw
    try:
      res=la.start_server_flow(skip_auto_tune=True); assert res["ok"],res
      deadline=time.time()+10
      while time.time()<deadline and la.SERVER.state!="ready": time.sleep(0.05)
      assert la.SERVER.state=="ready",(la.SERVER.state,la.SERVER.message)
      body=json.dumps({"model":"Fake","messages":[{"role":"user","content":"forcecut"}],"max_tokens":1,"stream":False}).encode()
      req=urllib.request.Request(f"http://127.0.0.1:{public}/v1/chat/completions",data=body,method="POST",headers={"Content-Type":"application/json"})
      with urllib.request.urlopen(req,timeout=20) as r: obj=json.loads(r.read().decode())
      assert obj["choices"][0]["message"]["content"] == "Teil eins Teil zwei.", obj
      assert obj["choices"][0]["finish_reason"] == "stop", obj
      assert obj["autopilot_guardian"]["complete"] is True, obj
      assert obj["autopilot_guardian"]["continuations"] == 1, obj
    finally:
      la.SERVER.stop(); la.GUARDIAN.stop(); la.STATE.refresh_hardware=orig


def test_guardian_rejects_input_beyond_learned_cuda_ceiling_instead_of_truncating():
    import urllib.request, urllib.error, json, time
    model, hw, _ = fixture()
    binary=guardian_binary(); caps=la.probe_binary(binary)
    flags=set(caps.get("flags") or []); caps["flash_attn"]="--flash-attn" in flags; caps["n_cpu_moe"]=False
    la.STATE.model=model; la.STATE.hardware=hw; la.STATE.caps=caps
    la.CONFIG.set("profile","guardian-cap-test"); la.CONFIG.set("manual",{}); la.CONFIG.set("extra_args","")
    la.CONFIG.set("guardian_enabled",True); la.CONFIG.set("guardian_unlimited_output",True)
    la.CONFIG.set("runtime_optimizer",True); la.CONFIG.set("autotune_first_use",False); la.CONFIG.set("context_autotune",False)
    plan=la.build_plan(model,hw,"sweetspot",caps=caps); plan.ctx=32768; la.STATE.plan=plan
    key=la.context_tuning_key(model,hw,caps,"guardian-cap-test",32768)
    la.TUNING_PROFILES.put(key,{"created_at":time.time(),"profile":"guardian-cap-test","context_size":32768,"tuning_schema":4,
      "overrides":{"ctx":32768},"decode_tps":20.0,"model_fingerprint":la.model_fingerprint(model),
      "hardware_fingerprint":la.hardware_fingerprint(hw),"build_fingerprint":la.build_fingerprint(caps)})
    public=la.free_port(19800); la.CONFIG.set("port",public)
    orig=la.STATE.refresh_hardware; la.STATE.refresh_hardware=lambda: hw
    try:
      res=la.start_server_flow(skip_auto_tune=True); assert res["ok"],res
      deadline=time.time()+10
      while time.time()<deadline and la.SERVER.state!="ready": time.sleep(0.05)
      body=json.dumps({"model":"Fake","messages":[{"role":"user","content":"oversize"}],"stream":False}).encode()
      req=urllib.request.Request(f"http://127.0.0.1:{public}/v1/chat/completions",data=body,method="POST",headers={"Content-Type":"application/json"})
      try:
        urllib.request.urlopen(req,timeout=20)
        raise AssertionError("oversize request should not be sent to a too-small context")
      except urllib.error.HTTPError as exc:
        assert exc.code == 413, exc
        obj=json.loads(exc.read().decode())
        assert obj["error"]["type"] == "autopilot_context_capacity", obj
    finally:
      la.SERVER.stop(); la.GUARDIAN.stop(); la.STATE.refresh_hardware=orig


TEST_NAMES = [
    "test_plan_and_command",
    "test_tuner_end_to_end",
    "test_cuda_arch_hint",
    "test_cuda_failure_classification",
    "test_cuda_binary_failover",
    "test_fit_crash_recovery_and_persistent_log",
    "test_tuner_autostops_running_server",
    "test_tuner_reuses_and_learns_fit_off",
    "test_tuner_waits_for_model_health_not_just_tcp_port",
    "test_model_fingerprint_is_path_independent",
    "test_legacy_profile_migrates",
    "test_mtp_adaptive_extension_and_joint_refinement",
    "test_mtp_output_mismatch_is_not_selected",
    "test_auto_first_use_tunes_stores_starts_and_reuses",
    "test_flash_off_is_restored_explicitly",
    "test_capacity_recovery_finds_stable_moe_socket",
    "test_profile_keeps_original_baseline_and_winner_provenance",
    "test_legacy_single_profile_does_not_fake_a_context_curve",
    "test_context_profiles_are_keyed_and_selected_by_required_size",
    "test_default_start_uses_largest_measured_context_without_retune",
    "test_runtime_output_reserve_learns_from_real_answer_lengths",
    "test_guardian_removes_max_tokens_and_records_runtime",
    "test_guardian_auto_continues_truncated_chat_without_silent_cut",
    "test_guardian_rejects_input_beyond_learned_cuda_ceiling_instead_of_truncating",
]


def main() -> int:
    try:
        if len(sys.argv) >= 3 and sys.argv[1] == "--one":
            name = sys.argv[2]
            if name not in TEST_NAMES:
                raise SystemExit("unknown test: " + name)
            globals()[name]()
            print("PASS " + name.removeprefix("test_"), flush=True)
            # Einige simulierte HTTP-Server besitzen noch daemonisierte Reader-Threads.
            # Der Einzeltest ist fertig; Prozess hart beenden verhindert Port-/Thread-Leaks
            # und macht die Suite plattformübergreifend deterministisch.
            shutil.rmtree(TMP, ignore_errors=True)
            sys.stdout.flush(); sys.stderr.flush()
            os._exit(0)

        # Runtime-/Port-/Thread-Tests laufen absichtlich pro Prozess isoliert.
        # So beweist jeder Test seinen eigenen Start-/Stop-Lebenszyklus und kann
        # keinen späteren Test durch einen noch ablaufenden Socket-Thread verfälschen.
        for name in TEST_NAMES:
            cp = __import__("subprocess").run(
                [sys.executable, str(Path(__file__).resolve()), "--one", name],
                timeout=90,
            )
            if cp.returncode != 0:
                return cp.returncode or 1
        print("ALL TESTS PASSED")
        return 0
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
