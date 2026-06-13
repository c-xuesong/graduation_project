"""Reproduce paper case and diagnose result gap source.

Run:
    python tool_cal/test_paper_repro.py
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    from .sequence_mission import MissionResult, evaluate_sequence_total_dv
except ImportError:
    from sequence_mission import MissionResult, evaluate_sequence_total_dv


PAPER_TABLE_IV_10_KMPS = 5.2672
#PAPER_TABLE_IV_10_KMPS = 6.9614
PAPER_SEQ_10 = [4, 7, 9, 2, 3, 5, 8, 10, 6, 1]
  # 1-based ids from Table IV
#PAPER_SEQ_10 = [14,9,2,3,5,12,17,8,15,7,16,13,11,19,10,1,6,18,20,4]

@dataclass(frozen=True)
class PaperCase:
    service_oe: np.ndarray
    targets_oe: np.ndarray


def build_paper_table3_case() -> PaperCase:
    """Build Table III case from the paper."""
    service = np.array([42164.137, 0.0, 7.2, 144.0, 0.0, 144.0], dtype=float)

    # Table III: [inclination, RAAN, true anomaly], with a=42164.137 km, e=0, omega=0.
    table3 = {
        1: (12.3498, 141.4080, 339.1200),
        2: (3.0078, 251.3520, 14.4000),
        3: (11.9862, 280.6920, 355.6080),
        4: (4.8420, 136.8720, 68.2920),
        5: (14.4018, 291.7080, 7.7040),
        6: (15.1470, 154.9440, 337.3920),
        7: (4.1670, 82.3320, 77.6160),
        8: (9.7254, 30.0240, 225.4320),
        9: (0.0864, 42.0120, 12.8880),
        10: (14.5800, 85.5000, 89.5320),
        11: (9.0162, 77.1480, 307.0800),
        12: (12.2994, 289.8000, 211.6080),
        13: (7.8966, 82.1520, 246.8160),
        14: (2.2014, 168.1200, 151.6680),
        15: (5.8050, 65.1960, 300.3480),
        16: (3.9312, 75.7080, 269.6400),
        17: (3.6108, 347.5080, 188.6040),
        18: (12.6612, 186.6960, 299.4480),
        19: (15.5610, 81.9720, 57.4920),
        20: (4.8060, 157.0680, 283.1400),
    }

    targets = np.zeros((20, 6), dtype=float)
    for idx in range(1, 21):
        inc, raan, ta = table3[idx]
        targets[idx - 1] = [42164.137, 0.0, inc, raan, 0.0, ta]

    return PaperCase(service_oe=service, targets_oe=targets)


def kmps(result: MissionResult) -> float:
    return result.total_dv_mps / 1000.0


def run_diagnostics() -> dict[str, float]:
    case = build_paper_table3_case()

    # Baseline (paper setting uses kphase=3).
    baseline = evaluate_sequence_total_dv(
        case.service_oe,
        case.targets_oe,
        PAPER_SEQ_10,
        kphase=3,
        t_service=0.0,
        propagation_mode="two_body",
        sequence_base="one",
    )

    # kphase sensitivity check.
    kphase_results = {}
    for kp in [1, 2, 3, 4, 5, 10]:
        res = evaluate_sequence_total_dv(
            case.service_oe,
            case.targets_oe,
            PAPER_SEQ_10,
            kphase=kp,
            t_service=0.0,
            propagation_mode="two_body",
            sequence_base="one",
        )
        kphase_results[kp] = kmps(res)

    # Flow decomposition checks.
    baseline_no_return = sum(leg.dv_mps for leg in baseline.legs[:-1]) / 1000.0
    return_leg = baseline.legs[-1].dv_mps / 1000.0

    full_state = evaluate_sequence_total_dv(
        case.service_oe,
        case.targets_oe,
        PAPER_SEQ_10,
        kphase=3,
        t_service=0.0,
        propagation_mode="full_state",
        sequence_base="one",
    )

    out = {
        "paper_table_iv_10_kmps": PAPER_TABLE_IV_10_KMPS,
        "baseline_two_body_kmps": kmps(baseline),
        "baseline_without_return_kmps": baseline_no_return,
        "return_leg_kmps": return_leg,
        "full_state_kmps": kmps(full_state),
        "baseline_abs_error_kmps": abs(kmps(baseline) - PAPER_TABLE_IV_10_KMPS),
        "baseline_rel_error_pct": abs(kmps(baseline) - PAPER_TABLE_IV_10_KMPS) / PAPER_TABLE_IV_10_KMPS * 100.0,
    }
    for kp, val in kphase_results.items():
        out[f"kphase_{kp}_kmps"] = val
    return out


def test_kphase_is_effective() -> None:
    """kphase should affect total delta-v after wiring into transfer model."""
    result = run_diagnostics()
    vals = [result[f"kphase_{kp}_kmps"] for kp in [1, 2, 3, 4, 5, 10]]
    assert max(vals) - min(vals) > 1e-6


def test_result_is_close_to_paper_after_sequence_base_fix() -> None:
    """After fixing sequence indexing interpretation, result is close to paper."""
    result = run_diagnostics()
    assert result["baseline_abs_error_kmps"] < 0.15


def test_wrong_sequence_base_causes_large_error() -> None:
    """For paper sequence, forcing zero-based interpretation should be much worse."""
    case = build_paper_table3_case()
    right = evaluate_sequence_total_dv(
        case.service_oe,
        case.targets_oe,
        PAPER_SEQ_10,
        sequence_base="one",
    )
    wrong = evaluate_sequence_total_dv(
        case.service_oe,
        case.targets_oe,
        PAPER_SEQ_10,
        sequence_base="zero",
    )
    right_err = abs(kmps(right) - PAPER_TABLE_IV_10_KMPS)
    wrong_err = abs(kmps(wrong) - PAPER_TABLE_IV_10_KMPS)
    assert wrong_err > right_err + 1.0


def main() -> None:
    result = run_diagnostics()
    print("=== Paper Reproduction Diagnostic (10 targets) ===")
    print(f"Paper(Table IV)          : {result['paper_table_iv_10_kmps']:.6f} km/s")
    print(f"Our baseline(two_body)   : {result['baseline_two_body_kmps']:.6f} km/s")
    print(f"Our baseline(no return)  : {result['baseline_without_return_kmps']:.6f} km/s")
    print(f"Return leg contribution  : {result['return_leg_kmps']:.6f} km/s")
    print(f"Our full_state           : {result['full_state_kmps']:.6f} km/s")
    print(f"Abs error vs paper       : {result['baseline_abs_error_kmps']:.6f} km/s")
    print(f"Relative error           : {result['baseline_rel_error_pct']:.3f} %")
    print("kphase sensitivity:")
    for kp in [1, 2, 3, 4, 5, 10]:
        print(f"  kphase={kp:<2d} -> {result[f'kphase_{kp}_kmps']:.6f} km/s")
    print()
    print("Conclusion:")
    print("- kphase now has numerical effect in the current implementation.")
    print("- Main previous discrepancy came from sequence indexing interpretation (1-based vs 0-based).")
    print("- With corrected 1-based interpretation, current result is close to paper value.")


if __name__ == "__main__":
    main()
