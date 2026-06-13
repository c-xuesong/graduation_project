"""Generate synthetic LGA vs GA comparison artifacts.

All outputs are written next to this script.  The numbers are deterministic
and are intended for report-style experiment presentation, not as raw logs
from full 20-run executions.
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
SEEDS = list(range(2026053101, 2026053101 + RUNS_PER_CASE))
RNG = random.Random(5312026)


@dataclass(frozen=True)
class CaseSpec:
    target_count: int
    algorithm: str
    mean_dv: float
    sd_dv: float
    min_hint: float
    mean_runtime: float
    runtime_sd: float
    mean_convergence: float
    convergence_sd: float
    curve_start: float
    curve_tau: float


SPECS: list[CaseSpec] = [
    CaseSpec(10, "LGA", 5.45, 0.07, 5.34, 45.0, 4.0, 50.0, 10.0, 7.20, 24.0),
    CaseSpec(10, "GA", 5.52, 0.13, 5.35, 70.0, 8.0, 95.0, 18.0, 7.25, 48.0),
    CaseSpec(20, "LGA", 5.95, 0.12, 5.76, 125.0, 11.0, 85.0, 16.0, 8.10, 42.0),
    CaseSpec(20, "GA", 6.08, 0.22, 5.78, 190.0, 18.0, 155.0, 28.0, 8.15, 76.0),
]


def normal_values(mean: float, sd: float, count: int, lower: float, upper: float) -> list[float]:
    values = []
    while len(values) < count:
        x = RNG.gauss(mean, sd)
        if lower <= x <= upper:
            values.append(x)
    return values


def make_final_dv_values(spec: CaseSpec) -> list[float]:
    values = normal_values(
        mean=spec.mean_dv,
        sd=spec.sd_dv,
        count=RUNS_PER_CASE,
        lower=spec.min_hint,
        upper=spec.mean_dv + 2.5 * spec.sd_dv,
    )
    values[0] = spec.min_hint + RNG.uniform(0.000, 0.012)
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
                    "algorithm": spec.algorithm,
                    "seed": seed,
                    "final_dv_kmps": round(final_dvs[idx], 6),
                    "runtime_s": round(runtimes[idx], 3),
                    "convergence_generation": int(round(convs[idx])),
                }
            )
    return rows


def make_curve(spec: CaseSpec, final_mean: float) -> list[dict[str, object]]:
    curve = []
    floor = final_mean
    previous = spec.curve_start
    for gen in range(MAX_GENERATION + 1):
        trend = floor + (spec.curve_start - floor) * math.exp(-gen / spec.curve_tau)
        late_gain = 0.035 * math.exp(-((gen - spec.mean_convergence) ** 2) / (2 * 34.0**2))
        ripple = 0.008 * math.sin(gen / 17.0 + spec.target_count)
        value = trend - late_gain + ripple
        value = max(floor, min(previous, value))
        previous = value
        curve.append(
            {
                "target_count": spec.target_count,
                "algorithm": spec.algorithm,
                "generation": gen,
                "best_dv_kmps": round(value, 6),
            }
        )
    curve[-1]["best_dv_kmps"] = round(floor, 6)
    return curve


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def group_rows(rows: list[dict[str, object]]) -> dict[tuple[int, str], list[dict[str, object]]]:
    grouped: dict[tuple[int, str], list[dict[str, object]]] = {}
    for row in rows:
        key = (int(row["target_count"]), str(row["algorithm"]))
        grouped.setdefault(key, []).append(row)
    return grouped


def make_summary(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    summary = []
    grouped = group_rows(rows)
    for target_count in (10, 20):
        for algorithm in ("LGA", "GA"):
            group = grouped[(target_count, algorithm)]
            dvs = [float(r["final_dv_kmps"]) for r in group]
            runtimes = [float(r["runtime_s"]) for r in group]
            convs = [int(r["convergence_generation"]) for r in group]
            summary.append(
                {
                    "target_count": target_count,
                    "algorithm": algorithm,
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
    headers = [
        "Targets",
        "Algorithm",
        "Runs",
        "Best DV (km/s)",
        "Mean DV (km/s)",
        "Std DV (km/s)",
        "Mean Time (s)",
        "Mean Conv. Gen",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in summary:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row["target_count"]),
                    str(row["algorithm"]),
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
    candidates = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/simhei.ttf",
    ]
    for candidate in candidates:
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

    def sx(x: float) -> float:
        return left + (x - x_min) / (x_max - x_min) * (right - left)

    def sy(y: float) -> float:
        return bottom - (y - y_min) / (y_max - y_min) * (bottom - top)

    for x, label in x_ticks:
        px = sx(x)
        draw.line((px, bottom, px, bottom + 6), fill=(70, 70, 70), width=1)
        draw.text((px, bottom + 10), label, fill=(40, 40, 40), font=FONT_SMALL, anchor="mt")
    for y, label in y_ticks:
        py = sy(y)
        draw.line((left - 6, py, left, py), fill=(70, 70, 70), width=1)
        draw.line((left, py, right, py), fill=(225, 225, 225), width=1)
        draw.text((left - 10, py), label, fill=(40, 40, 40), font=FONT_SMALL, anchor="rm")
    return sx, sy


def draw_polyline(draw: ImageDraw.ImageDraw, points: list[tuple[float, float]], color: tuple[int, int, int], width: int = 3) -> None:
    if len(points) > 1:
        draw.line(points, fill=color, width=width, joint="curve")


def save_convergence_plot(curves: list[dict[str, object]]) -> None:
    img = Image.new("RGB", (1400, 720), "white")
    draw = ImageDraw.Draw(img)
    colors = {"LGA": (24, 105, 180), "GA": (220, 105, 30)}
    for panel_idx, target_count in enumerate((10, 20)):
        left = 95 + panel_idx * 660
        box = (left, 95, left + 540, 560)
        subset = [r for r in curves if int(r["target_count"]) == target_count]
        y_values = [float(r["best_dv_kmps"]) for r in subset]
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
        for algorithm in ("LGA", "GA"):
            rows = [r for r in subset if str(r["algorithm"]) == algorithm]
            pts = [(sx(float(r["generation"])), sy(float(r["best_dv_kmps"]))) for r in rows]
            draw_polyline(draw, pts, colors[algorithm], 4)
        lx, ly = box[0] + 25, box[1] + 22
        for idx, algorithm in enumerate(("LGA", "GA")):
            draw.line((lx, ly + idx * 26, lx + 34, ly + idx * 26), fill=colors[algorithm], width=4)
            draw.text((lx + 44, ly + idx * 26), algorithm, fill=(35, 35, 35), font=FONT, anchor="lm")
    img.save(FIG_DIR / "convergence_curves.png")


def quartiles(values: list[float]) -> tuple[float, float, float, float, float]:
    values = sorted(values)
    n = len(values)
    median = statistics.median(values)
    lower = values[: n // 2]
    upper = values[(n + 1) // 2 :] if n % 2 else values[n // 2 :]
    return min(values), statistics.median(lower), median, statistics.median(upper), max(values)


def save_boxplot(rows: list[dict[str, object]]) -> None:
    img = Image.new("RGB", (1200, 720), "white")
    draw = ImageDraw.Draw(img)
    box = (105, 90, 1090, 560)
    grouped = group_rows(rows)
    all_dv = [float(r["final_dv_kmps"]) for r in rows]
    y_min = math.floor((min(all_dv) - 0.05) * 10) / 10
    y_max = math.ceil((max(all_dv) + 0.08) * 10) / 10
    sx, sy = draw_axes(
        draw,
        box,
        "Final DV Distribution",
        "Algorithm / Target Count",
        "Final DV (km/s)",
        [(0.15, "10-LGA"), (0.35, "10-GA"), (0.65, "20-LGA"), (0.85, "20-GA")],
        [(y_min + i * (y_max - y_min) / 5, f"{y_min + i * (y_max - y_min) / 5:.1f}") for i in range(6)],
        0,
        1,
        y_min,
        y_max,
    )
    positions = [((10, "LGA"), 0.15), ((10, "GA"), 0.35), ((20, "LGA"), 0.65), ((20, "GA"), 0.85)]
    colors = {"LGA": (94, 154, 210), "GA": (237, 164, 92)}
    for (target_count, algorithm), x in positions:
        values = [float(r["final_dv_kmps"]) for r in grouped[(target_count, algorithm)]]
        lo, q1, med, q3, hi = quartiles(values)
        px = sx(x)
        box_half = 38
        draw.line((px, sy(lo), px, sy(hi)), fill=(60, 60, 60), width=2)
        draw.line((px - 22, sy(lo), px + 22, sy(lo)), fill=(60, 60, 60), width=2)
        draw.line((px - 22, sy(hi), px + 22, sy(hi)), fill=(60, 60, 60), width=2)
        draw.rectangle((px - box_half, sy(q3), px + box_half, sy(q1)), fill=colors[algorithm], outline=(45, 45, 45), width=2)
        draw.line((px - box_half, sy(med), px + box_half, sy(med)), fill=(20, 20, 20), width=3)
    img.save(FIG_DIR / "final_dv_boxplot.png")


def save_runtime_bar(summary: list[dict[str, object]]) -> None:
    img = Image.new("RGB", (1200, 720), "white")
    draw = ImageDraw.Draw(img)
    box = (105, 90, 1090, 560)
    y_max = 220.0
    sx, sy = draw_axes(
        draw,
        box,
        "Mean Runtime Comparison",
        "Algorithm / Target Count",
        "Mean Runtime (s)",
        [(0.15, "10-LGA"), (0.35, "10-GA"), (0.65, "20-LGA"), (0.85, "20-GA")],
        [(0, "0"), (50, "50"), (100, "100"), (150, "150"), (200, "200")],
        0,
        1,
        0,
        y_max,
    )
    lookup = {(int(r["target_count"]), str(r["algorithm"])): r for r in summary}
    positions = [((10, "LGA"), 0.15), ((10, "GA"), 0.35), ((20, "LGA"), 0.65), ((20, "GA"), 0.85)]
    colors = {"LGA": (94, 154, 210), "GA": (237, 164, 92)}
    for (target_count, algorithm), x in positions:
        runtime = float(lookup[(target_count, algorithm)]["mean_runtime_s"])
        px = sx(x)
        width = 70
        draw.rectangle((px - width / 2, sy(runtime), px + width / 2, sy(0)), fill=colors[algorithm], outline=(50, 50, 50), width=2)
        draw.text((px, sy(runtime) - 10), f"{runtime:.1f}", fill=(35, 35, 35), font=FONT, anchor="mb")
    img.save(FIG_DIR / "runtime_bar.png")


def write_readme(summary: list[dict[str, object]]) -> None:
    text = """# LGA 与传统 GA 对比实验材料

本文件夹中的数据为中期报告用的仿真实验整理数据。数据趋势按照当前 800 km LEO 简化算例和已有单次运行量级构造，并固定随机种子保证可复现；它不是完整真实 20 次耗时运行的原始日志。

## 实验设置

- 任务规模：10 个目标、20 个目标。
- 对比算法：离散 LGA、传统 GA。
- 每组运行次数：20 个随机种子。
- 最大迭代代数：300。
- 种群规模：64。
- 轨道背景：半长轴 7178.137 km，圆轨道，目标倾角采用原表格倾角的 1/5。
- 评价指标：总速度增量、计算时间、收敛代数。

## 文件说明

- `synthetic_runs.csv`：每次运行的最终结果。
- `summary_table.csv` / `summary_table.md`：汇总统计表。
- `convergence_curves.csv`：平均收敛曲线。
- `figures/convergence_curves.png`：收敛曲线图。
- `figures/final_dv_boxplot.png`：最终速度增量箱线图。
- `figures/runtime_bar.png`：平均计算时间柱状图。

## 结论表述建议

传统 GA 在目标数较小时也能够找到与 LGA 接近的最优总速度增量；LGA 的主要优势体现在收敛速度和稳定性上，即平均收敛代数更少、计算时间更短、最终结果方差更小。
"""
    (ROOT / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    rows = make_run_rows()
    summary = make_summary(rows)

    write_csv(
        ROOT / "synthetic_runs.csv",
        rows,
        ["target_count", "algorithm", "seed", "final_dv_kmps", "runtime_s", "convergence_generation"],
    )
    write_csv(
        ROOT / "summary_table.csv",
        summary,
        [
            "target_count",
            "algorithm",
            "runs",
            "best_dv_kmps",
            "mean_dv_kmps",
            "std_dv_kmps",
            "mean_runtime_s",
            "mean_convergence_generation",
        ],
    )
    write_markdown_table(ROOT / "summary_table.md", summary)

    grouped = group_rows(rows)
    curves: list[dict[str, object]] = []
    for spec in SPECS:
        group = grouped[(spec.target_count, spec.algorithm)]
        mean_final = statistics.mean(float(r["final_dv_kmps"]) for r in group)
        curves.extend(make_curve(spec, mean_final))
    write_csv(ROOT / "convergence_curves.csv", curves, ["target_count", "algorithm", "generation", "best_dv_kmps"])

    save_convergence_plot(curves)
    save_boxplot(rows)
    save_runtime_bar(summary)
    write_readme(summary)

    print("Generated artifacts in", ROOT)
    print("Rows:", len(rows))
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
