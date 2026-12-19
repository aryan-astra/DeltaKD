"""Summarize local DeltaKD training dynamics and resource measurements."""

import argparse
import hashlib
import json
import math
from collections import defaultdict, deque
from pathlib import Path
from statistics import fmean

from .report import _write_csv

_WINDOW = 10
_PAIRED = ("plain", "mirror", "consistency", "bridge", "permuted")
_COMPONENTS = ("aligned_js", "relative_loss")
_NAMES = {
    "base": "Untuned", "teacher": "Teacher", "sft": "SFT", "labels": "Change labels",
    "features": "Features", "distances": "Distances", "delta": "DeltaKD",
    "soft": "Soft targets", "shuffled": "Shuffled",
    "worst": "Hardest answer", "focused": "Hardest answer + Δ",
    **{method: method.title() for method in _PAIRED},
}
_STEP_FIELDS = ("step", "epoch", "elapsed_s", "ce", "auxiliary", "loss", "gradient_norm",
                "lr", "skipped")
_STEP_COLUMNS = ("run", "seed", "method", *_STEP_FIELDS, "batch_rows", "ce_mean_10", "mean_ce")


def _digest(path):
    if path.is_file():
        with path.open("rb") as fp:
            return hashlib.file_digest(fp, "sha256").hexdigest()
    return None


def _jsonl(path):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig") as fp:
        return [json.loads(line) for line in fp if line.strip()]


def _telemetry(path):
    samples = _jsonl(path)
    gpus = [gpu for sample in samples for gpu in sample.get("gpus", [])]

    def aggregate(rows, key, fn):
        values = [row[key] for row in rows if row.get(key) is not None]
        return round(fn(values), 2) if values else None

    return dict(
        samples=len(samples), gpu_samples=len(gpus),
        gpu_sample_mean_pct=aggregate(gpus, "util_pct", fmean),
        gpu_sample_max_mib=aggregate(gpus, "used_mib", max),
        gpu_total_mib=aggregate(gpus, "total_mib", max),
        cpu_sample_mean_pct=aggregate(samples, "cpu_pct", fmean),
        ram_sample_max_gib=aggregate(samples, "ram_used_gib", max),
        ram_total_gib=aggregate(samples, "ram_total_gib", max),
    )


def _load(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    cfg = data["config"]
    method, seed = cfg["method"], cfg["seed"]
    if method not in _NAMES or type(seed) is not int:
        raise ValueError("Unknown experiment method or invalid seed")
    folder = path.parent
    log = folder / "steps.jsonl"
    telemetry = folder / "telemetry.jsonl"
    manifest_hash = _digest(path)
    key = dict(run=manifest_hash[:12], method=method, seed=seed)
    if cfg.get("adapter"):
        stage = "adapter evaluation"
    elif method == "teacher" and data.get("train_rows"):
        stage = "teacher extraction"
    elif method in ("base", "teacher"):
        stage = "evaluation"
    else:
        stage = "training"
    rows = []
    window = deque(maxlen=_WINDOW)
    for i, step in enumerate(_jsonl(log), 1):
        if stage != "training" or step["step"] != i or not math.isfinite(step["ce"]):
            raise ValueError(f"Unexpected or corrupt step log for {key['run']}")
        window.append(step.get("mean_ce", step["ce"]))
        rows.append({**key, **{field: step.get(field) for field in _STEP_FIELDS},
                     **{field: step[field] for field in _COMPONENTS if field in step},
                     "batch_rows": len(step["ids"]), "ce_mean_10": fmean(window),
                     "mean_ce": window[-1]})
    if data.get("steps", len(rows)) != len(rows):
        raise ValueError(f"Step log differs from manifest for {key['run']}")
    fields = ("model", "revision", "gpu", "cuda", "train_rows", "eval_rows", "params_trained",
              "peak_allocated_mib", "load_s", "teacher_cache_s", "training_s", "evaluation_s",
              "wall_s")
    times, n = data.get("evaluation_s"), data.get("eval_rows")
    adapter_file = folder / "adapter" / "adapter_model.safetensors"
    adapter = data.get("adapter_sha256") or _digest(adapter_file)
    cache = folder / "teacher.pt"
    run = {
        **key, "stage": stage, "completed": data.get("completed") is True,
        **{k: data.get(k) for k in fields},
        **{k: cfg.get(k) for k in ("eval_batch", "layer", "quartets", "epochs", "lr", "weight")},
        "eval_ms_per_query": times * 1000 / n if n and times is not None else None,
        "steps": len(rows), "skipped": sum(bool(r["skipped"]) for r in rows),
        "teacher_cache_bytes": cache.stat().st_size if cache.is_file() else None,
        **_telemetry(telemetry), "dataset_sha256": data.get("hash"),
        "manifest_sha256": manifest_hash, "adapter_sha256": adapter,
        "steps_sha256": _digest(log), "telemetry_sha256": _digest(telemetry),
    }
    return run, rows


def _paired_summary(ax, panels, ink, gray):
    """Use the sixth panel for the five methods' final training windows."""
    ax.set_axis_off()
    ax.set_title("Trailing means at the last step", loc="left", color=ink,
                 fontsize=10, weight="bold", pad=9)
    columns = ("Method", "Answer CE", "Aligned JS", "Relative loss")
    for i, (run, rows) in enumerate(panels, 1):
        values = [_NAMES[run["method"]], f"{rows[-1]['ce_mean_10']:.3g}"]
        for key in _COMPONENTS:
            tail = [row.get(key) for row in rows[-_WINDOW:]]
            values.append("—" if None in tail else f"{fmean(tail):.3g}")
        for j, (x, label) in enumerate(zip((0, 0.49, 0.73, 1), columns)):
            options = dict(transform=ax.transAxes, ha="right" if j else "left", fontsize=9)
            if i == 1:
                ax.text(x, 0.87, label, color=gray, weight="bold", **options)
            ax.text(x, 0.87 - 0.17 * i, values[j], color=ink, **options)


def _plot(seed, panels, output):
    try:
        from matplotlib.figure import Figure
        from matplotlib.ticker import MaxNLocator
    except ImportError:
        return False

    ink, gray = "#172c40", "#4d6477"
    ncols = min(2, len(panels))
    nrows = math.ceil(len(panels) / ncols)
    height = 1.38 + 2.64 * nrows
    fig = Figure(figsize=(6.8 if ncols == 1 else 10.8, height), facecolor="white")
    axes = fig.subplots(nrows, ncols, sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.63 / height,
                        top=1 - 1.37 / height, hspace=0.57, wspace=0.19)
    fig.text(0.03, 1 - 0.31 / height, f"Answer cross-entropy   /   seed {seed}",
             color=ink, fontsize=16, weight="bold")
    fig.text(0.03, 1 - 0.61 / height, "Pale lines show individual batches. "
             "Bold lines show the trailing 10-step mean.", fontsize=10, color=gray)
    fig.text(0.5, 0.1 / height, "Training step", ha="center", fontsize=10, color=gray)
    ceiling = max(0.01, max(r["mean_ce"] for _, rows in panels for r in rows))
    for ax, (run, rows) in zip(axes.flat, panels):
        x = [r["step"] for r in rows]
        y = [r["ce_mean_10"] for r in rows]
        color = "#07715e" if run["method"] in ("delta", "bridge") else "#26578d"
        ax.plot(x, [r["mean_ce"] for r in rows], color="#bbcbd9", linewidth=0.95)
        ax.plot(x, y, color=color, linewidth=2.2)
        ax.scatter(x[-1], y[-1], color=color, s=28, zorder=3)
        name = _NAMES[run["method"]]
        ax.set_title(f"{name}   /   {run['run'][:6]}", loc="left", color=ink,
                     fontsize=10, weight="bold", pad=9)
        ax.set_title(f"End  {y[-1]:.3g}", loc="right", fontsize=10, color=color, pad=9)
        ax.set_ylim(-0.04 * ceiling, ceiling * 1.06)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.tick_params(length=0, labelsize=9, colors=gray, labelbottom=True, labelleft=True)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#e5ebf1", linewidth=0.7)
        ax.set_axisbelow(True)
    for ax in list(axes.flat)[len(panels):]:
        if tuple(run["method"] for run, _ in panels) == _PAIRED:
            _paired_summary(ax, panels, ink, gray)
        else:
            ax.set_visible(False)
    for ext in ("svg", "png"):
        fig.savefig(output / f"curves-seed-{seed}.{ext}", dpi=220, bbox_inches="tight",
                    pad_inches=0.24)
    return True


def _value(x):
    return "—" if x is None else f"{x:,.2f}"


def build_curves(source, output):
    """Emit aggregate metrics without copying input paths, prompts or session details."""
    source, output = Path(source), Path(output)
    files = sorted(source.rglob("manifest.json"))
    if not files:
        raise ValueError("No experiment manifests found")
    folders = {p.parent for p in files}
    if any(p.parent not in folders for p in source.rglob("steps.jsonl")):
        raise ValueError("Step log without a corresponding manifest")
    runs = [_load(p) for p in files]
    if len({run["run"] for run, _ in runs}) != len(runs):
        raise ValueError("Duplicate experiment manifest")
    order = {method: i for i, method in enumerate(_PAIRED)}
    runs.sort(key=lambda pair: (pair[0]["seed"], pair[0]["stage"],
                                order.get(pair[0]["method"], len(order)), pair[0]["method"]))
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "runs.csv", runs[0][0].keys(), (r for r, _ in runs))
    steps = [row for _, rows in runs for row in rows]
    components = tuple(k for k in _COMPONENTS if any(k in row for row in steps))
    _write_csv(output / "steps.csv", _STEP_COLUMNS + components, steps)

    text = [
        "# Training and resource use", "",
        "[Run measurements](runs.csv) · [Training steps](steps.csv)", "",
        "Each row describes one run. Its identifier is the start of its manifest SHA-256. "
        "The CSV includes the full digests and evaluation batch sizes.", "",
        "| Run | Seed | Method | Stage | GPU | Wall s | Train s | Extract s | Peak MiB | Queries "
        "| ms/query |",
        "|:--|--:|:--|:--|:--|--:|--:|--:|--:|--:|--:|",
    ]
    curves = defaultdict(list)
    for run, rows in runs:
        status = "" if run["completed"] else " (incomplete)"
        text.append(
            f"| {run['run']} | {run['seed']} | {run['method']} | {run['stage']}{status} "
            f"| {run['gpu'] or '—'} | {_value(run['wall_s'])} "
            f"| {_value(run['training_s'])} "
            f"| {_value(run['teacher_cache_s'])} | {_value(run['peak_allocated_mib'])} "
            f"| {run['eval_rows'] if run['completed'] else '—'} "
            f"| {_value(run['eval_ms_per_query'])} |"
        )
        if rows and run["completed"]:
            curves[run["seed"]].append((run, rows))
    text.extend([
        "",
        "Wall time includes model loading. Extraction time covers teacher forward passes "
        "and feature capture on training questions. It excludes saving the cache. "
        "Training row counts describe available data, even for untuned runs.", "",
        "Milliseconds per query divide batched evaluation time by all evaluation questions "
        "across the run. This excludes tokenization, model loading and teacher extraction. "
        "Compare timings only on the same hardware, question set and batch configuration.", "",
        "Peak MiB measures the maximum GPU memory allocated by PyTorch across the run. "
        "Telemetry in the CSV uses unweighted snapshots across phases and devices. "
        "Those samples can miss peaks or include other processes.", "",
        "Training curves cover completed runs only. Each point uses up to 10 consecutive "
        "batches, including skipped optimizer updates. The plotted loss excludes auxiliary "
        "objectives. Lower training loss alone does not establish better test accuracy.", "",
    ])
    for seed, panels in curves.items():
        if _plot(seed, panels, output):
            stem = f"curves-seed-{seed}"
            text.extend([f"[![Training curves for seed {seed}]({stem}.png)]({stem}.svg)", ""])
    report = output / "curves.md"
    report.write_text("\n".join(text), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(build_curves(args.input, args.output))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
