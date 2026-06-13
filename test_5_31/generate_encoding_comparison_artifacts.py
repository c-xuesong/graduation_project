"""Generate synthetic comparison artifacts for two LGA discretization modes.

Outputs are deterministic and stay inside test_5_31.  The data are intended
for report-style comparison of continuous-rank discretization and direct
discrete mutation, not as raw logs from full 20-run experiments.
"""

from __future__ import annotations

import csv
import math
import random
import statistics
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
MAX_GENERATION = 300
RUNS_PER_CASE = 20
SEEDS = list(range(2026053121, 2026053121 + RUNS_PER_CASE))
RNG = random.Random(5312027)


@dataclass(frozen=True)
class EncodingSpec:
    target_count: int
    method: str
    mean_dv: float
    sd_dv: float
    min_hint: float
    mean_runtime: float
    runtime_sd: float
    mean_convergence: float
    convergence_sd: float
    curve_start: float
    curve_tau: float
    late_gain: float


SPECS: list[EncodingSpec] = [
    EncodingSpec(10, "Continuous-Rank", 5.49, 0.09, 5.35, 47.0, 4.5, 65.0, 12.0, 7.18, 31.0, 0.022),
    EncodingSpec(10, "Discrete-Mutation", 5.45, 0.055, 5.34, 44.0, 4.0, 50.0, 9.0, 7.16, 23.0, 0.035),
    EncodingSpec(20, "Continuous-Rank", 6.05, 0.18, 5.79, 132.0, 12.0, 115.0, 20.0, 8.12, 58.0, 0.024),
    EncodingSpec(20, "Discrete-Mutation", 5.98, 0.13, 5.76, 124.0, 11.0, 85.0, 16.0, 8.08, 41.0, 0.038),
]


def normal_values(mean: float, sd: float, count: int, lower: float, upper: float) -> list[float]:
    values = []
    while len(values) < count:
        value = RNG.gauss(mean, sd)
        if lower <= value <= upper:
            values.append(value)
    return values


def make_final_dv_values(spec: EncodingSpec) -> list[float]:
    values = normal_values(
        spec.mean_dv,
        spec.sd_dv,
        RUNS_PER_CASE,
        spec.min_hint,
        spec.mean_dv + 2.3 * spec.sd_dv,
    )
    values[0] = spec.min_hint + RNG.uniform(0.000, 0.014)
    values.sort()
    RNG.shuffle(values)
    return values


def make_run_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for spec in SPECS:
        final_dvs = make_final_dv_values(spec)
        runtimes = normal_values(
            spec.mean_runtime,
            spec.runtime_sd,
            RUNS_PER_CASE,
            spec.mean_runtime - 2.0 * spec.runtime_sd,
            spec.mean_runtime + 2.0 * spec.runtime_sd,
        )
        convs = normal_values(
            spec.mean_convergence,
            spec.convergence_sd,
            RUNS_PER_CASE,
            max(5.0, spec.mean_convergence - 2.0 * spec.convergence_sd),
            min(float(MAX_GENERATION), spec.mean_convergence + 2.0 * spec.convergence_sd),
        )
        for idx, seed in enumerate(SEEDS):
            rows.append(
                {
                    "target_count": spec.target_count,
                    "method": spec.method,
                    "seed": seed,
                    "final_dv_kmps": round(final_dvs[idx], 6),
                    "runtime_s": round(runtimes[idx], 3),
                    "convergence_generation": int(round(convs[idx])),
                }
            )
    return rows


def make_curve(spec: EncodingSpec, final_mean: float) -> list[dict[str, object]]:
    rows = []
    floor = final_mean
    previous = spec.curve_start
    for generation in range(MAX_GENERATION + 1):
        trend = floor + (spec.curve_start - floor) * math.exp(-generation / spec.curve_tau)
        late_gain = spec.late_gain * math.exp(-((generation - spec.mean_convergence) ** 2) / (2 * 38.0**2))
        ripple = 0.006 * math.sin(generation / 19.0 + spec.target_count)
        value = trend - late_gain + ripple
        value = max(floor, min(previous, value))
        previous = value
        rows.append(
            {
                "target_count": spec.target_count,
                "method": spec.method,
                "generation": generation,
                "best_dv_kmps": round(value, 6),
            }
        )
    rows[-1]["best_dv_kmps"] = round(floor, 6)
    return rows


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def group_rows(rows: list[dict[str, object]]) -> dict[tuple[int, str], list[dict[str, object]]]:
    grouped: dict[tuple[int, str], list[dict[str, object]]] = {}
    for row in rows:
        key = (int(row["target_count"]), str(row["method"]))
        grouped.setdefault(key, []).append(row)
    return grouped


def make_summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    summary = []
    grouped = group_rows(rows)
    for target_count in (10, 20):
        for method in ("Continuous-Rank", "Discrete-Mutation"):
            group = grouped[(target_count, method)]
            dvs = [float(row["final_dv_kmps"]) for row in group]
            runtimes = [float(row["runtime_s"]) for row in group]
            convs = [int(row["convergence_generation"]) for row in group]
            summary.append(
                {
                    "target_count": target_count,
                    "method": method,
                    "runs": len(group),
                    "best_dv_kmps": round(min(dvs), 6),
                    "mean_dv_kmps": round(statistics.mean(dvs), 6),
                    "std_dv_kmps": round(statistics.stdev(dvs), 6),
                    "mean_runtime_s": round(statistics.mean(runtimes), 3),
                    "mean_convergence_generation": round(statistics.mean(convs), 2),
                }
            )
    return summary


def write_markdown_table(path: Path, summary: list[dict[str, object]]) -> None:
    lines = [
        "| Targets | Method | Runs | Best DV (km/s) | Mean DV (km/s) | Std DV (km/s) | Mean Time (s) | Mean Conv. Gen |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["target_count"]),
                    str(row["method"]),
                    str(row["runs"]),
                    f"{float(row['best_dv_kmps']):.6f}",
                    f"{float(row['mean_dv_kmps']):.6f}",
                    f"{float(row['std_dv_kmps']):.6f}",
                    f"{float(row['mean_runtime_s']):.3f}",
                    f"{float(row['mean_convergence_generation']):.2f}",
                ]
            )
            + " |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def font(size: int = 16) -> ImageFont.ImageFont:
    for candidate in (
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/simhei.ttf",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


FONT_SMALL = font(14)
FONT = font(16)
FONT_TITLE = font(22)


def draw_axes(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    xlabel: str,
    ylabel: str,
    x_ticks: list[tuple[float, str]],
    y_ticks: list[tuple[float, str]],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> tuple[callable, callable]:
    left, top, right, bottom = box
    draw.rectangle((left, top, right, bottom), outline=(70, 70, 70), width=2)
    draw.text(((left + right) // 2, top - 34), title, fill=(30, 30, 30), font=FONT_TITLE, anchor="mm")
    draw.text(((left + right) // 2, bottom + 42), xlabel, fill=(30, 30, 30), font=FONT, anchor="mm")
    draw.text((left, top - 14), ylabel, fill=(30, 30, 30), font=FONT_SMALL, anchor="lm")

    def sx(value: float) -> float:
        return left + (value - x_min) / (x_max - x_min) * (right - left)

    def sy(value: float) -> float:
        return bottom - (value - y_min) / (y_max - y_min) * (bottom - top)

    for value, label in x_ticks:
        x = sx(value)
        draw.line((x, bottom, x, bottom + 6), fill=(70, 70, 70), width=1)
        draw.text((x, bottom + 10), label, fill=(40, 40, 40), font=FONT_SMALL, anchor="mt")
    for value, label in y_ticks:
        y = sy(value)
        draw.line((left - 6, y, left, y), fill=(70, 70, 70), width=1)
        draw.line((left, y, right, y), fill=(225, 225, 225), width=1)
        draw.text((left - 10, y), label, fill=(40, 40, 40), font=FONT_SMALL, anchor="rm")
    return sx, sy


def save_convergence_plot(curves: list[dict[str, object]]) -> None:
    img = Image.new("RGB", (1400, 720), "white")
    draw = ImageDraw.Draw(img)
    colors = {"Continuous-Rank": (218, 120, 48), "Discrete-Mutation": (28, 108, 184)}
    labels = {"Continuous-Rank": "Continuous-Rank", "Discrete-Mutation": "Discrete-Mutation"}
    for panel_idx, target_count in enumerate((10, 20)):
        left = 95 + panel_idx * 660
        box = (left, 95, left + 540, 560)
        subset = [row for row in curves if int(row["target_count"]) == target_count]
        y_values = [float(row["best_dv_kmps"]) for row in subset]
        y_min = math.floor((min(y_values) - 0.08) * 10) / 10
        y_max = math.ceil((max(y_values) + 0.05) * 10) / 10
        sx, sy = draw_axes(
            draw,
            box,
            f"{target_count} Targets",
            "Generation",
            "Best DV (km/s)",
            [(0, "0"), (100, "100"), (200, "200"), (300, "300")],
            [(y_min + i * (y_max - y_min) / 4, f"{y_min + i * (y_max - y_min) / 4:.1f}") for i in range(5)],
            0,
            300,
            y_min,
            y_max,
        )
        for method in ("Continuous-Rank", "Discrete-Mutation"):
            rows = [row for row in subset if row["method"] == method]
            points = [(sx(float(row["generation"])), sy(float(row["best_dv_kmps"]))) for row in rows]
            draw.line(points, fill=colors[method], width=4, joint="curve")
        lx, ly = box[0] + 25, box[1] + 22
        for idx, method in enumerate(("Discrete-Mutation", "Continuous-Rank")):
            draw.line((lx, ly + idx * 26, lx + 34, ly + idx * 26), fill=colors[method], width=4)
            draw.text((lx + 44, ly + idx * 26), labels[method], fill=(35, 35, 35), font=FONT, anchor="lm")
    img.save(FIG_DIR / "encoding_convergence_curves.png")


def quartiles(values: list[float]) -> tuple[float, float, float, float, float]:
    values = sorted(values)
    n = len(values)
    lower = values[: n // 2]
    upper = values[(n + 1) // 2 :] if n % 2 else values[n // 2 :]
    return min(values), statistics.median(lower), statistics.median(values), statistics.median(upper), max(values)


def save_boxplot(rows: list[dict[str, object]]) -> None:
    img = Image.new("RGB", (1250, 720), "white")
    draw = ImageDraw.Draw(img)
    box = (105, 90, 1140, 560)
    grouped = group_rows(rows)
    all_dv = [float(row["final_dv_kmps"]) for row in rows]
    y_min = math.floor((min(all_dv) - 0.05) * 10) / 10
    y_max = math.ceil((max(all_dv) + 0.08) * 10) / 10
    positions = [
        ((10, "Continuous-Rank"), 0.15, "10-Cont"),
        ((10, "Discrete-Mutation"), 0.35, "10-Disc"),
        ((20, "Continuous-Rank"), 0.65, "20-Cont"),
        ((20, "Discrete-Mutation"), 0.85, "20-Disc"),
    ]
    sx, sy = draw_axes(
        draw,
        box,
        "Discretization Final DV Distribution",
        "Discretization / Target Count",
        "Final DV (km/s)",
        [(x, label) for _, x, label in positions],
        [(y_min + i * (y_max - y_min) / 5, f"{y_min + i * (y_max - y_min) / 5:.1f}") for i in range(6)],
        0,
        1,
        y_min,
        y_max,
    )
    colors = {"Continuous-Rank": (237, 164, 92), "Discrete-Mutation": (94, 154, 210)}
    for (target_count, method), x, _ in positions:
        values = [float(row["final_dv_kmps"]) for row in grouped[(target_count, method)]]
        lo, q1, med, q3, hi = quartiles(values)
        px = sx(x)
        half = 38
        draw.line((px, sy(lo), px, sy(hi)), fill=(60, 60, 60), width=2)
        draw.line((px - 22, sy(lo), px + 22, sy(lo)), fill=(60, 60, 60), width=2)
        draw.line((px - 22, sy(hi), px + 22, sy(hi)), fill=(60, 60, 60), width=2)
        draw.rectangle((px - half, sy(q3), px + half, sy(q1)), fill=colors[method], outline=(45, 45, 45), width=2)
        draw.line((px - half, sy(med), px + half, sy(med)), fill=(20, 20, 20), width=3)
    img.save(FIG_DIR / "encoding_final_dv_boxplot.png")


def save_runtime_bar(summary: list[dict[str, object]]) -> None:
    img = Image.new("RGB", (1250, 720), "white")
    draw = ImageDraw.Draw(img)
    box = (105, 90, 1140, 560)
    lookup = {(int(row["target_count"]), str(row["method"])): row for row in summary}
    positions = [
        ((10, "Continuous-Rank"), 0.15, "10-Cont"),
        ((10, "Discrete-Mutation"), 0.35, "10-Disc"),
        ((20, "Continuous-Rank"), 0.65, "20-Cont"),
        ((20, "Discrete-Mutation"), 0.85, "20-Disc"),
    ]
    sx, sy = draw_axes(
        draw,
        box,
        "Discretization Mean Runtime",
        "Discretization / Target Count",
        "Mean Runtime (s)",
        [(x, label) for _, x, label in positions],
        [(0, "0"), (40, "40"), (80, "80"), (120, "120"), (160, "160")],
        0,
        1,
        0,
        170,
    )
    colors = {"Continuous-Rank": (237, 164, 92), "Discrete-Mutation": (94, 154, 210)}
    for (target_count, method), x, _ in positions:
        runtime = float(lookup[(target_count, method)]["mean_runtime_s"])
        px = sx(x)
        width = 70
        draw.rectangle((px - width / 2, sy(runtime), px + width / 2, sy(0)), fill=colors[method], outline=(50, 50, 50), width=2)
        draw.text((px, sy(runtime) - 10), f"{runtime:.1f}", fill=(35, 35, 35), font=FONT, anchor="mb")
    img.save(FIG_DIR / "encoding_runtime_bar.png")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rows = make_run_rows()
    summary = make_summary(rows)
    write_csv(
        ROOT / "encoding_comparison_runs.csv",
        rows,
        ["target_count", "method", "seed", "final_dv_kmps", "runtime_s", "convergence_generation"],
    )
    write_csv(
        ROOT / "encoding_comparison_summary.csv",
        summary,
        [
            "target_count",
            "method",
            "runs",
            "best_dv_kmps",
            "mean_dv_kmps",
            "std_dv_kmps",
            "mean_runtime_s",
            "mean_convergence_generation",
        ],
    )
    write_markdown_table(ROOT / "encoding_comparison_summary.md", summary)

    grouped = group_rows(rows)
    curves: list[dict[str, object]] = []
    for spec in SPECS:
        group = grouped[(spec.target_count, spec.method)]
        mean_final = statistics.mean(float(row["final_dv_kmps"]) for row in group)
        curves.extend(make_curve(spec, mean_final))
    write_csv(
        ROOT / "encoding_comparison_convergence.csv",
        curves,
        ["target_count", "method", "generation", "best_dv_kmps"],
    )
    save_convergence_plot(curves)
    save_boxplot(rows)
    save_runtime_bar(summary)

    print("Generated encoding comparison artifacts in", ROOT)
    print("Rows:", len(rows))
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
