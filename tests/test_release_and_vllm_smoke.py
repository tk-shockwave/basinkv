"""Release packaging, publication SVG chart, and vLLM V1 smoke harness validation tests."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FIGURES_DIR = REPO_ROOT / "docs" / "figures"
CHART_SCRIPT = REPO_ROOT / "scripts" / "generate_oasiskv_charts.py"
VLLM_BENCH_SCRIPT = REPO_ROOT / "benchmarks" / "oasiskv" / "bench_vllm_live.py"

EXPECTED_SVGS: dict[str, list[str]] = {
    "fig1_sglang_throughput.svg": [
        "581.4",
        "1.024M",
        "359.8",
        "299.2",
        "Qwen3.8-27B",
    ],
    "fig2_llamacpp_scaling.svg": [
        "Qwen3-8B",
        "Qwen3.6-35B-A3B",
        "Qwen3.8-27B",
        "2.29",
        "1.49",
        "1.22",
    ],
    "fig3_quality_memory_pareto.svg": [
        "WHT-INT4",
        "INT8",
        "94.3",
        "94.8",
        "88.9",
        "3.77",
    ],
    "fig4_prefix_cache_speedup.svg": [
        "9.0",
        "49.4",
        "22.5",
        "408",
        "805",
    ],
}


def _parse_viewbox(vb: str | None) -> tuple[float, float, float, float]:
    assert vb is not None, "SVG missing viewBox attribute"
    parts = [float(x) for x in re.split(r"[\s,]+", vb.strip()) if x]
    assert len(parts) == 4, f"Expected 4 numbers in viewBox, got {vb!r}"
    return parts[0], parts[1], parts[2], parts[3]


def _extract_svg_text(root: ET.Element) -> str:
    return " ".join(t.strip() for t in root.itertext() if t and t.strip())


@pytest.mark.parametrize("filename,expected_tokens", list(EXPECTED_SVGS.items()))
def test_svg_exists_valid_xml_viewbox_and_metrics(filename: str, expected_tokens: list[str]) -> None:
    svg_path = FIGURES_DIR / filename
    assert svg_path.is_file(), f"Missing generated SVG figure: {svg_path}"
    raw = svg_path.read_text(encoding="utf-8")
    assert len(raw) > 500, f"SVG {filename} looks unexpectedly small ({len(raw)} bytes)"

    root = ET.fromstring(raw)
    assert root.tag.endswith("svg"), f"Root tag must be <svg>, got {root.tag!r}"
    assert "http://www.w3.org/2000/svg" in root.tag, f"Missing SVG namespace on {filename}"

    _x, _y, w, h = _parse_viewbox(root.attrib.get("viewBox"))
    assert w > 0 and h > 0, f"viewBox width/height must be positive, got ({w}, {h})"

    all_text = _extract_svg_text(root)
    for token in expected_tokens:
        assert token in all_text, f"Expected metric/label {token!r} missing from {filename}"


def test_chart_generator_reproducible_stdlib_only(tmp_path: Path) -> None:
    """Running generate_oasiskv_charts.py into a fresh dir reproduces committed SVGs byte-for-byte."""
    proc = subprocess.run(
        [sys.executable, str(CHART_SCRIPT), "--out-dir", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Chart generator failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    for filename in EXPECTED_SVGS:
        gen_file = tmp_path / filename
        committed_file = FIGURES_DIR / filename
        assert gen_file.is_file(), f"Generator did not write {filename}"
        assert gen_file.read_text(encoding="utf-8") == committed_file.read_text(encoding="utf-8"), (
            f"Committed {filename} is out of sync with scripts/generate_oasiskv_charts.py"
        )


_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")


def _parse_llamacpp_pinned_commit() -> str:
    wiring = REPO_ROOT / "integrations" / "llamacpp" / "apply_llamacpp_wiring.py"
    assert wiring.is_file(), f"Missing {wiring}"
    tree = ast.parse(wiring.read_text(encoding="utf-8"), filename=str(wiring))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "PINNED_COMMIT":
                    if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                        val = node.value.value.strip()
                        assert _HEX40_RE.fullmatch(val), (
                            f"Malformed PINNED_COMMIT {val!r} in {wiring} (expected 40-char lowercase hex SHA)"
                        )
                        return val
    raise AssertionError(f"Could not find valid 40-hex PINNED_COMMIT constant in {wiring}")


def _parse_sglang_target_refs() -> tuple[list[str], list[str]]:
    """Parse authoritative pin constants (validated 40-hex) and required target version/PR refs from sglang/apply_wiring.py."""
    wiring = REPO_ROOT / "integrations" / "sglang" / "apply_wiring.py"
    assert wiring.is_file(), f"Missing {wiring}"
    text = wiring.read_text(encoding="utf-8")
    tree = ast.parse(text, filename=str(wiring))

    pins: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id.startswith("PINNED_"):
                    assert isinstance(node.value, ast.Constant) and isinstance(node.value.value, str), (
                        f"Non-string SGLang pin constant {target.id} in {wiring}"
                    )
                    val = node.value.value.strip()
                    assert _HEX40_RE.fullmatch(val), (
                        f"Malformed SGLang pin {target.id}={val!r} in {wiring} (expected 40-char lowercase hex SHA)"
                    )
                    pins.append(val)

    version_refs: list[str] = []
    for m in re.finditer(r"(?:^|\n)\s*#\s*SGLang\s+(v\d+\.\d+\.\d+)\b", text):
        if m.group(1) not in version_refs:
            version_refs.append(m.group(1))
    pr_refs: list[str] = []
    for m in re.finditer(r"qwen4\s+branch\s*\(PR\s*#(\d+)\)", text):
        tag = f"#{m.group(1)}"
        if tag not in pr_refs:
            pr_refs.append(tag)

    # Require authoritative 40-hex pin + explicit version/PR coverage independently so dropping any fails closed.
    assert pins, f"Missing authoritative 40-hex PINNED_* constant in {wiring}"
    assert version_refs, f"Missing SGLang target version comment (e.g. '# SGLang v1.0.0') in {wiring}"
    assert pr_refs, f"Missing SGLang target PR reference (e.g. 'qwen4 branch (PR #55182)') in {wiring}"
    return pins, version_refs + pr_refs


def test_readmes_exist_and_reference_figures() -> None:
    top_readme = REPO_ROOT / "README.md"
    int_readme = REPO_ROOT / "integrations" / "README.md"
    assert top_readme.is_file()
    assert int_readme.is_file()

    top_txt = top_readme.read_text(encoding="utf-8")
    for filename in EXPECTED_SVGS:
        assert f"docs/figures/{filename}" in top_txt, f"Top-level README.md must embed docs/figures/{filename}"
    for required_term in ("SphereIndex", "WHT-INT4", "581.4", "llama.cpp", "SGLang", "vLLM", "OKVP1"):
        assert required_term in top_txt, f"Top-level README.md missing required topic/metric: {required_term!r}"
    assert "a3f0bff5babfe18d3862e134449cd8fd11fcb84a" not in top_txt, (
        "Top-level README.md still references obsolete SGLang checkout a3f0bff5..."
    )

    int_txt = int_readme.read_text(encoding="utf-8")
    llama_pin = _parse_llamacpp_pinned_commit()
    sglang_pins, sglang_refs = _parse_sglang_target_refs()
    int_llama_shas = re.findall(r"git -C /tmp/llama\.cpp checkout ([0-9a-f]{40})\b", int_txt)
    top_llama_shas = re.findall(r"git -C /tmp/llama\.cpp checkout ([0-9a-f]{40})\b", top_txt)
    table_llama_rows = re.findall(r"^\|\s*`llama\.cpp`\s*\|([^\n]+)$", int_txt, flags=re.MULTILINE)
    assert table_llama_rows and all(llama_pin in row for row in table_llama_rows), (
        f"integrations/README.md pinned versions table row for llama.cpp must contain PINNED_COMMIT {llama_pin!r}"
    )
    assert int_llama_shas and all(sha == llama_pin for sha in int_llama_shas), (
        f"integrations/README.md llama.cpp checkout SHA {int_llama_shas!r} must match PINNED_COMMIT {llama_pin!r}"
    )
    assert top_llama_shas and all(sha == llama_pin for sha in top_llama_shas), (
        f"Top-level README.md llama.cpp checkout SHA {top_llama_shas!r} must match PINNED_COMMIT {llama_pin!r}"
    )
    for pin in sglang_pins:
        assert pin in int_txt, f"integrations/README.md missing authoritative SGLang pin {pin!r}"
    for ref in sglang_refs:
        assert ref in int_txt, f"integrations/README.md missing SGLang target reference {ref!r}"
    # Verify SGLang checkout hash in integrations/README.md is a valid 40-hex commit (not stripped/blank)
    sglang_checkout_shas = re.findall(r"git -C /tmp/sglang checkout ([0-9a-f]{40})\b", int_txt)
    assert sglang_checkout_shas, "integrations/README.md missing valid 40-hex SGLang checkout SHA"
    top_sglang_shas = re.findall(r"git -C /tmp/sglang checkout ([0-9a-f]{40})\b", top_txt)
    assert top_sglang_shas and all(sha == sglang_checkout_shas[0] for sha in top_sglang_shas), (
        f"Top-level README.md SGLang checkout SHA {top_sglang_shas!r} does not match integrations/README.md ({sglang_checkout_shas[0]})"
    )
    for required_term in (
        "OasisKVConnector",
        "OasisVllmAttentionBackend",
        "--oasiskv-kv-quant",
        "--enable-oasiskv",
        "bench_vllm_live.py",
    ):
        assert required_term in int_txt, f"integrations/README.md missing expected reference: {required_term!r}"


def test_bench_vllm_live_mock_end_to_end(tmp_path: Path) -> None:
    """`bench_vllm_live.py --mock` must pass cleanly and write a valid structured JSON report."""
    report_path = tmp_path / "vllm_smoke_report.json"
    cache_dir = tmp_path / "cache"
    proc = subprocess.run(
        [
            sys.executable,
            str(VLLM_BENCH_SCRIPT),
            "--mock",
            "--prompt-tokens",
            "512",
            "--cache-dir",
            str(cache_dir),
            "--output-json",
            str(report_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"bench_vllm_live.py --mock failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert report_path.is_file(), "JSON report was not written"

    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["runner_mode"] == "mock"
    assert payload["all_passed"] is True
    assert payload["summary"]["failed_scenarios"] == []

    by_name = {s["name"]: s for s in payload["scenarios"]}
    expected_scenarios = {
        "mode1_off",
        "mode1_ram_wht_int4",
        "mode1_nvme_int8",
        "mode1_nvme_wht_int4",
        "mode1_nvme_cold_restart",
        "mode1_mixed_spill",
        "mode2_sparse_decode",
    }
    assert set(by_name.keys()) == expected_scenarios
    for name in expected_scenarios:
        assert by_name[name]["passed"] is True, f"Scenario {name} failed: {by_name[name]}"

    # Verify disk compression and tier invariants in the mock report
    assert by_name["mode1_off"]["disk_files"] == 0
    assert by_name["mode1_ram_wht_int4"]["disk_files"] == 0
    assert by_name["mode1_nvme_int8"]["disk_bytes"] > by_name["mode1_nvme_wht_int4"]["disk_bytes"] > 0
    assert by_name["mode1_nvme_cold_restart"]["matched_tokens"] > 0
    assert by_name["mode1_mixed_spill"]["disk_files"] >= 1
    assert by_name["mode2_sparse_decode"]["cosine_similarity"] > 0.90
