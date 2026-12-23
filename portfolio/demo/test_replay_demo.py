"""Unit tests for replay_demo.py."""

import json
from pathlib import Path
import sys
import pytest

# Ensure demo directory is in sys.path
_DEMO_DIR = Path(__file__).resolve().parent
if str(_DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(_DEMO_DIR))

from replay_demo import (
    find_base_dir,
    load_json,
    format_ci,
    parse_line_a_workloads,
    parse_line_a_correctness,
    parse_line_b_retrieval,
    parse_line_b_pooling_trap,
    get_hypotheses_matrix,
    build_complete_report,
    print_cli_tables,
    main,
)


def test_find_base_dir():
    base = find_base_dir()
    assert base.exists()
    assert (base / "tei4-upstream-pr").exists() or (base / "portfolio" / "tei4-upstream-pr").exists()


def test_load_json_existing_and_missing(tmp_path):
    missing = tmp_path / "missing.json"
    assert load_json(missing) == {}

    real = tmp_path / "data.json"
    real.write_text(json.dumps({"test_key": 42}), encoding="utf-8")
    assert load_json(real) == {"test_key": 42}


def test_format_ci():
    assert format_ci(None) == "N/A"
    assert format_ci([]) == "N/A"
    assert format_ci([1.104, 1.147]) == "[+10.4% … +14.7%]"
    # Higher direction (default)
    assert format_ci([0.975, 0.998]) == "[-2.5% … -0.2%]"
    # Lower direction (speedup inverted)
    res_lower = format_ci([0.9754408, 0.9983417], direction="lower")
    assert res_lower == "[+0.2% … +2.5%]"


def test_parse_line_a_workloads_directions():
    fake_summary = {
        "workloads": {
            "conc32_batch32_short": {
                "direction": "higher",
                "arm_medians": {"stock": 222464.9, "patch1": 251309.9, "patch0": 221119.7},
                "patch1_over_stock": {
                    "median": 1.13018,
                    "mean_ci95": [1.10375, 1.14658],
                },
                "patch1_latency_p50_over_stock": {
                    "median": 0.88507,
                },
                "patch0_over_stock": {
                    "median": 0.99395,
                },
            },
            "seq_batch8_mixed": {
                "direction": "lower",
                "arm_medians": {"stock": 5.23, "patch1": 5.13, "patch0": 5.21},
                "patch1_over_stock": {
                    "median": 0.98595,
                    "mean_ci95": [0.97529, 0.99790],
                },
                "patch1_latency_p50_over_stock": {
                    "median": 0.98656,
                },
                "patch0_over_stock": {
                    "median": 0.99747,
                },
            },
        }
    }
    rows = parse_line_a_workloads(fake_summary)
    assert len(rows) == 2

    # Higher workload
    r_high = rows[0]
    assert r_high["key"] == "conc32_batch32_short"
    assert abs(r_high["speedup_pct"] - 13.018) < 0.01
    assert abs(r_high["latency_p50_delta_pct"] - (-11.493)) < 0.01
    assert "[+10.4% … +14.7%]" in r_high["speedup_ci95"]
    assert abs(r_high["patch0_control"] - 0.99395) < 0.001

    # Lower workload (speedup inverted: faster is positive)
    r_low = rows[1]
    assert r_low["key"] == "seq_batch8_mixed"
    assert r_low["speedup_pct"] > 1.0  # +1.4%
    assert abs(r_low["speedup_pct"] - 1.425) < 0.01
    assert "[+0.2% … +2.5%]" in r_low["speedup_ci95"]
    assert r_low["latency_p50_delta_pct"] < 0  # -1.3% latency reduction


def test_parse_line_a_correctness():
    fake_corr = {
        "vec-r1-patch0": {"min_cos_vs_first_stock": 0.999907},
        "vec-r1-patch1": {"min_cos_vs_first_stock": 0.999912},
        "vec-r1-stock": {"min_cos_vs_first_stock": 1.0},
    }
    res = parse_line_a_correctness(fake_corr)
    assert res["single_input_byte_identical"] is True
    assert abs(res["batched_min_cosine"] - 0.999907) < 1e-6
    assert "PASS" in res["parity_verdict"]


def test_parse_line_b_retrieval():
    fake_summary = {
        "results": {
            "bge-m3": {"recall_at_10": 0.79994, "mrr": 0.81067},
            "multilingual-e5-small": {"recall_at_10": 0.79050, "mrr": 0.80424},
        },
        "paired_bootstrap": {
            "metrics": {
                "recall_at_10": {
                    "e5_minus_bge_ci95": [-0.04783, 0.02867],
                },
                "mrr": {
                    "e5_minus_bge_ci95": [-0.04927, 0.03669],
                },
            }
        },
    }
    rows = parse_line_b_retrieval(fake_summary)
    assert len(rows) == 6
    r10 = next(r for r in rows if r["key"] == "recall_at_10")
    assert abs(r10["bge_m3"] - 79.994) < 0.01
    assert abs(r10["e5_small"] - 79.050) < 0.01
    assert abs(r10["delta_pp"] - (-0.944)) < 0.01
    assert r10["spans_zero"] is True


def test_parse_line_b_pooling_trap():
    trap_missing = parse_line_b_pooling_trap()
    assert trap_missing["available"] is False
    assert "correct_mean_pooling" not in trap_missing

    trap_empty = parse_line_b_pooling_trap({}, {})
    assert trap_empty["available"] is False

    trap_incomplete = parse_line_b_pooling_trap(
        {"results": {"multilingual-e5-small": {}}},
        {"results": {"multilingual-e5-small": {"recall_at_10": 0.79}}},
    )
    assert trap_incomplete["available"] is False

    mock_cls = {
        "results": {
            "multilingual-e5-small": {
                "recall_at_10": 0.720821,
                "ndcg_at_10": 0.652302,
                "mrr": 0.742947,
            }
        }
    }
    mock_mean = {
        "results": {
            "multilingual-e5-small": {
                "recall_at_10": 0.790500,
                "ndcg_at_10": 0.730500,
                "mrr": 0.804240,
            }
        }
    }
    trap_dynamic = parse_line_b_pooling_trap(mock_cls, mock_mean)
    assert trap_dynamic["available"] is True
    assert trap_dynamic["accidental_cls_pooling"]["recall_at_10"] == 72.08
    assert trap_dynamic["accidental_cls_pooling"]["ndcg_at_10"] == 65.23
    assert trap_dynamic["accidental_cls_pooling"]["mrr"] == 74.29
    assert trap_dynamic["correct_mean_pooling"]["recall_at_10"] == 79.05
    assert trap_dynamic["degradation"]["recall_at_10_drop_pp"] == -6.97
    assert trap_dynamic["degradation"]["ndcg_at_10_drop_pp"] == -7.82
    assert trap_dynamic["degradation"]["mrr_drop_pp"] == -6.13


def test_get_hypotheses_matrix():
    h_list = get_hypotheses_matrix()
    assert len(h_list) >= 8
    ids = {h["id"] for h in h_list}
    assert "H1" in ids
    assert "H3a" in ids
    assert "H4/H4d" in ids
    assert "H6.1" in ids

    h1 = next(h for h in h_list if h["id"] == "H1")
    assert h1["verdict"] == "KILL"

    h3a = next(h for h in h_list if h["id"] == "H3a")
    assert h3a["verdict"] == "PASS"


def test_build_complete_report_integration():
    base = find_base_dir()
    report = build_complete_report(base)
    assert "track_a_segmented_mean" in report
    assert "track_b_legal_retrieval" in report
    assert "hypotheses_matrix" in report

    workloads = report["track_a_segmented_mean"]["workloads"]
    assert len(workloads) >= 4
    short_w = next(w for w in workloads if w["key"] == "conc32_batch32_short")
    assert short_w["speedup_pct"] > 10.0  # +13.0%

    metrics = report["track_b_legal_retrieval"]["metrics"]
    r10 = next(m for m in metrics if m["key"] == "recall_at_10")
    assert abs(r10["delta_pp"]) < 1.5  # < 1 pp difference


def test_get_hypotheses_matrix_manifest(tmp_path):
    manifest_file = tmp_path / "hypotheses_manifest.json"
    manifest_file.write_text(json.dumps({
        "hypotheses": [
            {
                "id": "H_TEST",
                "name": "Test Hypothesis",
                "gate": "Speed >= 1.1x",
                "value": "1.25x speedup",
                "verdict": "PASS",
                "summary": "Passed cleanly.",
                "source_receipt": "receipts/test.json",
            }
        ]
    }), encoding="utf-8")
    items = get_hypotheses_matrix(manifest_file)
    assert len(items) == 1
    assert items[0]["id"] == "H_TEST"
    assert items[0]["verdict"] == "PASS"
    assert items[0]["measured_speedup"] == "1.25x speedup"


def test_print_cli_tables(capsys):
    base = find_base_dir()
    report = build_complete_report(base)
    print_cli_tables(report)
    captured = capsys.readouterr().out
    assert "Track A: TEI Fused Segmented FP16 Mean Pooling" in captured
    assert "Track B: US Legal Retrieval" in captured
    assert "Hypotheses H1-H6 Empirical Pass/Kill Matrix" in captured
    assert "H1" in captured
    assert "H3a" in captured


def test_main_cli_options(monkeypatch, capsys, tmp_path):
    # Test default
    monkeypatch.setattr(sys, "argv", ["replay_demo.py"])
    ret = main()
    assert ret == 0
    captured = capsys.readouterr().out
    assert "Track A: TEI Fused Segmented FP16 Mean Pooling" in captured

    # Test --json
    monkeypatch.setattr(sys, "argv", ["replay_demo.py", "--json"])
    ret = main()
    assert ret == 0
    json_out = capsys.readouterr().out
    data = json.loads(json_out)
    assert "track_a_segmented_mean" in data

    # Test --export-data
    export_file = tmp_path / "exported.json"
    monkeypatch.setattr(sys, "argv", ["replay_demo.py", "--export-data", str(export_file)])
    ret = main()
    assert ret == 0
    assert export_file.exists()
    exported = json.loads(export_file.read_text(encoding="utf-8"))
    assert "track_b_legal_retrieval" in exported

    # Test --all
    monkeypatch.setattr(sys, "argv", ["replay_demo.py", "--all"])
    ret = main()
    assert ret == 0
