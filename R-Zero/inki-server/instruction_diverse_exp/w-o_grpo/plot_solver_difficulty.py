"""CPU-only Solver p-hat plots using the saved ten-answer filter results.

python plot_solver_difficulty.py --iteration 1
Writes two PNGs and their source statistics into the run's plots/ directory.
The filtered plot counts parquet rows, including rows not sampled for training.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import tempfile

_mpl_cache = tempfile.TemporaryDirectory(prefix="rzero-plot-mpl-")
os.environ.setdefault("MPLCONFIGDIR", _mpl_cache.name)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pyarrow.parquet as pq


HERE = Path(__file__).resolve().parent
BLUE = "#2D749B"
ORANGE = "#C67B45"
SHADE = "#E9F2F7"
INK = "#263746"
MUTED = "#5A6976"
GRID = "#DCE4EB"
GRAY = "#8A99A5"
RED = "#C8514C"
POSITIONS = np.arange(11) / 10


def load_index(directory, pattern):
    rows = [row for path in sorted(directory.glob(pattern)) for row in json.loads(path.read_text())]
    index = {row["candidate_id"]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate candidate IDs in {directory}/{pattern}")
    return index


def histogram(values):
    values = np.asarray(values, dtype=float)
    rounded = np.rint(values * 10).astype(int)
    if not np.allclose(values, rounded / 10, rtol=0, atol=1e-10):
        raise ValueError("Non-tenth p-hat values need an explicit display decision")
    if np.any(rounded < 0) or np.any(rounded > 10):
        raise ValueError("p-hat outside [0, 1]")
    return np.bincount(rounded, minlength=11).astype(int)


def prepare_data(run, iteration):
    root = run / "outputs" / f"iter{iteration}_full"
    name = f"iter{iteration}_solver_full"
    manifest = json.loads((root / "manifest.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    generated = load_index(root / "generated", f"{name}_*.json")
    majority = load_index(root / "filtered", f"{name}_*_majority.json")
    answers = load_index(root / "filtered", f"{name}_*_answers.json")
    valid = {key for key, row in generated.items() if row["score"] == 0}
    if len(generated) != manifest["candidates_per_iteration"] or set(majority) != valid or set(answers) != valid:
        raise ValueError("Incomplete candidate or filter results")
    for key, row in majority.items():
        raw = answers[key]
        if len(raw["samples"]) != 10 or row["n_answers"] != 10 or len(raw["results"]) != 10:
            raise ValueError(f"Candidate {key} does not have ten retained extracted answers")
        if raw["results"] != [sample["answer"] for sample in raw["samples"]]:
            raise ValueError(f"Answer-list mismatch for {key}")
        if row["n_none"] != raw["results"].count("None"):
            raise ValueError(f"None-count mismatch for {key}")
        if not np.isclose(row["score"] * 10, round(row["score"] * 10)):
            raise ValueError(f"Noninteger majority-cluster size for {key}")

    parquet = pq.read_table(root / "parquet" / f"{name}.parquet").to_pylist()
    kept_ids = []
    for row in parquet:
        info = row["extra_info"]
        key = info["candidate_id"]
        result = majority[key]
        if info["question"] != generated[key]["question"] or info["p_hat"] != result["score"]:
            raise ValueError(f"Parquet metadata mismatch for {key}")
        label = row["reward_model"]["ground_truth"]
        if label != result["answer"] or label in ("", "None", None):
            raise ValueError(f"Invalid retained pseudo-label for {key}")
        kept_ids.append(key)
    expected = {
        key for key, row in majority.items()
        if row["heuristic_kept"] and 0.25 <= row["score"] <= 0.75 and row["answer"] not in ("", "None", None)
    }
    if len(set(kept_ids)) != len(kept_ids) or set(kept_ids) != expected:
        raise ValueError("Parquet rows differ from the original filter criteria")
    if (len(generated), len(valid), len(parquet)) != (summary["candidates"], summary["format_ok"], summary["filter_kept"]):
        raise ValueError("Candidate counts differ from summary.json")

    rollout_files = sorted((root / "logs" / "rollouts_solver").glob("*.jsonl"), key=lambda path: int(path.stem))
    if [int(path.stem) for path in rollout_files] != list(range(1, manifest["solver_steps"] + 1)):
        raise ValueError("The complete Solver training rollout logs are required")
    seen = Counter()
    for path in rollout_files:
        count = 0
        with path.open() as handle:
            for line in handle:
                record = json.loads(line)
                question = record["input"].split("\nuser\n", 1)[1].rsplit("\nassistant\n", 1)[0]
                seen[question] += 1
                count += 1
        if count != manifest["solver_batch_size"] * manifest["solver_rollouts"]:
            raise ValueError(f"Unexpected response count in {path}")
    pool = {row["extra_info"]["question"] for row in parquet}
    if set(seen) - pool:
        raise ValueError("Training questions are absent from the filtered pool")
    if any(count % manifest["solver_rollouts"] for count in seen.values()):
        raise ValueError("Question response counts do not match the rollout count")

    candidate_values = [row["score"] for row in majority.values()]
    filtered_values = [row["extra_info"]["p_hat"] for row in parquet]
    candidate_counts = histogram(candidate_values)
    filtered_counts = histogram(filtered_values)
    none_ids = {key for key, row in answers.items() if all(sample["answer"] == "None" for sample in row["samples"])}
    none_counts = histogram([majority[key]["score"] for key in none_ids])
    if int(candidate_counts.sum()) != len(majority) or int(filtered_counts.sum()) != len(parquet):
        raise ValueError("Histogram counts do not cover their input rows")
    stats = {
        "run": run.name,
        "iteration": iteration,
        "measure": "Largest historical answer-equivalence cluster share; not verified correctness",
        "bins": POSITIONS.tolist(),
        "candidates": {
            "total_generated": len(generated),
            "format_ok": len(valid),
            "format_failures": len(generated) - len(valid),
            "scores_missing": len(valid) - len(majority),
            "mean_p_hat_scored": float(np.mean(candidate_values)),
            "counts": candidate_counts.tolist(),
            "all_ten_none_counts": none_counts.tolist(),
            "all_ten_none": len(none_ids),
            "any_none": sum(row["n_none"] > 0 for row in majority.values()),
            "percentage_denominator": len(generated),
        },
        "filtered": {
            "rows": len(parquet),
            "unique_question_texts": len(pool),
            "mean_p_hat": float(np.mean(filtered_values)),
            "counts": filtered_counts.tolist(),
            "any_none": sum(majority[key]["n_none"] > 0 for key in kept_ids),
            "all_ten_none": len(set(kept_ids) & none_ids),
            "omitted_rows": 0,
            "percentage_denominator": len(parquet),
        },
        "actual_training": {
            "steps": len(rollout_files),
            "response_rows": sum(seen.values()),
            "question_exposures": sum(seen.values()) // manifest["solver_rollouts"],
            "unique_question_texts": len(seen),
            "pool_question_texts_not_seen": len(pool - set(seen)),
            "matching_unit": "Exact question text; duplicate candidate IDs are absent from training logs",
        },
        "notes": [
            "Duplicate candidate and parquet rows are retained.",
            f"All {len(parquet):,} filtered rows are displayed; no row was excluded for plotting.",
            "The filtered histogram describes the entire filtered pool, not training-exposure-weighted difficulty.",
            "None samples remain in historical p-hat denominators; agreement can contain shared wrong answers or verifier errors.",
            "No model inference or changes to training data are performed.",
        ],
    }
    return stats


def style_axis(ax, ymax, ylabel=None):
    ax.set_ylim(0, ymax)
    ax.set_yticks(np.arange(0, ymax + 0.01, 10))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#AFBCC7")
    ax.tick_params(axis="both", labelsize=14, colors=INK)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=15, labelpad=12)


def setup_histogram_axis(ax, ymax, ylabel):
    style_axis(ax, ymax, ylabel)
    ax.set_xlim(-0.04, 1.04)
    ax.set_xticks(POSITIONS)
    ax.set_xticklabels([f"{value:.1f}" for value in POSITIONS])
    ax.axvspan(0.25, 0.75, color=SHADE, zorder=0)


def header(fig, title, subtitle, left):
    fig.text(left, 0.94, title, fontsize=26, weight="bold", color=INK, va="top")
    fig.text(left, 0.865, subtitle, fontsize=15, color=MUTED, va="top")


def footers(fig, lines, left):
    for y, text in zip((0.155, 0.105, 0.055), lines):
        fig.text(left, y, text, fontsize=12, color=MUTED, va="center")


def plot_filtered(stats, out):
    data, training = stats["filtered"], stats["actual_training"]
    counts = np.asarray(data["counts"])
    percentage = 100 * counts / data["rows"]
    fig = plt.figure(figsize=(15.4, 8.8), facecolor="white")
    ax = fig.add_axes([0.085, 0.29, 0.89, 0.46])
    setup_histogram_axis(ax, 44, "Filtered training dataset rows (%)")
    ax.axvline(0.5, color=ORANGE, linestyle="--", linewidth=1.8, zorder=1)
    ax.bar(POSITIONS, percentage, width=0.033, color=BLUE, zorder=2)
    for x, n, pct in zip(POSITIONS, counts, percentage):
        if n:
            ax.text(x, pct + 0.9, f"{n:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=13,
                    color=INK, bbox={"facecolor": "white", "edgecolor": "none", "pad": 2.5}, zorder=3)
    ax.set_xlabel(r"Solver majority-vote share $\hat{p}$ at filtering", fontsize=15, labelpad=8)
    ax.legend(handles=[Patch(facecolor=SHADE, label="Accepted filtering band [0.25, 0.75]"),
                       Line2D([0], [0], color=ORANGE, linestyle="--", label="Reference 0.5")],
              loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.95, fontsize=13)
    header(fig, "Solver training question difficulty proxy",
           f"Frozen Challenger / iteration {stats['iteration']} / {data['rows']:,} filtered rows / mean p-hat = {data['mean_p_hat']:.3f}", 0.085)
    footers(fig, [
        f"Duplicate rows are retained. Shown: {data['rows']:,} filtered rows ({data['unique_question_texts']:,} distinct question texts).",
        f"Training: {training['question_exposures']:,} question exposures; {training['unique_question_texts']:,} distinct texts seen; {training['pool_question_texts_not_seen']:,} distinct pool texts unseen.",
        f"Any None: {data['any_none']:,}/{data['rows']:,} ({100 * data['any_none'] / data['rows']:.1f}%); all ten None: {data['all_ten_none']:,}. Agreement can include incorrect answers.",
    ], 0.085)
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)


def plot_candidates(stats, out):
    data = stats["candidates"]
    counts = np.asarray(data["counts"])
    none = np.asarray(data["all_ten_none_counts"])
    denominator = data["total_generated"]
    total_pct = 100 * counts / denominator
    blue_pct = 100 * (counts - none) / denominator
    none_pct = 100 * none / denominator
    fig = plt.figure(figsize=(19.5, 8.8), facecolor="white")
    ax = fig.add_axes([0.065, 0.29, 0.69, 0.46])
    other = fig.add_axes([0.805, 0.29, 0.175, 0.46])
    setup_histogram_axis(ax, 51, "All generated candidates (%)")
    style_axis(other, 51)
    other.spines["left"].set_visible(False)
    other.tick_params(axis="y", left=False, labelleft=False)
    ax.bar(POSITIONS, blue_pct, width=0.069, color=BLUE, zorder=2)
    ax.bar(POSITIONS, none_pct, bottom=blue_pct, width=0.069, color=ORANGE, zorder=2)
    for x, n, pct in zip(POSITIONS, counts, total_pct):
        if n:
            ax.text(x, pct + 0.9, f"{n:,}", ha="center", va="bottom", fontsize=12, color=INK)
    ax.set_xlabel(r"Solver majority-vote share $\hat{p}$ (0.1-wide bins)", fontsize=15, labelpad=8)
    ax.set_title("Available difficulty scores", fontsize=16, color=INK, pad=14)
    ax.legend(handles=[Patch(facecolor=BLUE, label="Scored candidates other than all-None"),
                       Patch(facecolor=ORANGE, label=f"All ten extracted answers are None ({data['all_ten_none']:,})"),
                       Patch(facecolor=SHADE, label="Accepted p-hat band [0.25, 0.75]")],
              loc="upper left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.95, fontsize=12)
    unscored = [data["scores_missing"], data["format_failures"]]
    unscored_pct = [100 * count / denominator for count in unscored]
    other.bar([0, 1], unscored_pct, width=0.58, color=[GRAY, RED], zorder=2)
    other.set_xlim(-0.65, 1.65)
    other.set_xticks([0, 1], ["Score not\nsaved", "Format\nfailure"])
    other.set_title("Unscored candidates", fontsize=16, color=INK, pad=14)
    for x, n, pct in zip([0, 1], unscored, unscored_pct):
        other.text(x, pct + 1.0, f"{n:,}\n({pct:.2f}%)", ha="center", va="bottom", fontsize=12, color=INK)
    header(fig, "Solver candidate difficulty proxy before filtering",
           f"Frozen Challenger / iteration {stats['iteration']} / {denominator:,} generated candidates / {data['format_ok']:,} available p-hat values", 0.065)
    footers(fig, [
        f"Each bar uses the {denominator:,}-candidate denominator. Duplicate questions are retained.",
        f"All {data['format_ok']:,} format-valid candidates have saved p-hat values, including later heuristic drops. Band membership alone does not imply retention.",
        f"Any None: {data['any_none']:,}/{data['format_ok']:,} ({100 * data['any_none'] / data['format_ok']:.1f}%); all ten None: {data['all_ten_none']:,}. Agreement can include incorrect answers.",
    ], 0.065)
    fig.savefig(out, dpi=180, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=HERE / "runs/section-frozen-328607")
    parser.add_argument("--iteration", type=int, default=1)
    args = parser.parse_args()
    stats = prepare_data(args.run, args.iteration)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": INK,
                         "axes.edgecolor": "#AFBCC7", "savefig.facecolor": "white"})
    out = args.run / "plots"
    out.mkdir(exist_ok=True)
    prefix = f"iter{args.iteration}_solver"
    plot_filtered(stats, out / f"{prefix}_filtered_difficulty.png")
    plot_candidates(stats, out / f"{prefix}_candidates_difficulty.png")
    path = out / f"{prefix}_difficulty_stats.json"
    path.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print(f"Saved two plots and statistics in {out}")


if __name__ == "__main__":
    main()
