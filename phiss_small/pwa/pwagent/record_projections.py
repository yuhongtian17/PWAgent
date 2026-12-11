"""Run the original fit driver and retain the numerical evidence used to draw its PNGs."""

import hashlib
import re
import runpy
import sys
from pathlib import Path

import numpy as np

from analyze_api import write_json


def component_window(label, centers, heights, fitted, counts, errors, scores, start, stop, peak):
    idx = slice(peak, peak + 3)
    return {"curve": label, "min_ratio": float(scores[peak]),
            "mass_range_GeV": [float(centers[start]), float(centers[stop + 2])],
            "samples": np.column_stack((centers[idx], heights[idx], fitted[idx], counts[idx])).tolist(),
            "data_errors": errors[idx].tolist() if errors is not None else None}


def mass_window(ax):
    observed = next((c for c in ax.containers if c.get_label() == "data"), None)
    total = next((line for line in ax.lines if line.get_label() == "total fit"), None)
    if observed is None or total is None:
        return None
    data = observed.lines[0]
    centers, counts = map(np.asarray, data.get_data())
    if len(centers) < 3:
        return None

    def sample(line):
        x, y = map(np.asarray, line.get_data())
        if line.get_drawstyle() == "steps-pre":
            return y[np.clip(np.searchsorted(x, centers, side="left"), 0, len(y) - 1)]
        return np.interp(centers, x, y)

    fitted = sample(total)
    errors = None
    if observed.has_yerr and observed.lines[2]:
        segments = observed.lines[2][-1].get_segments()
        if len(segments) == len(counts):
            errors = np.array([(s[-1, 1] - s[0, 1]) / 2 if len(s) == 2 else 0 for s in segments])
            errors[~np.isfinite(errors)] = 0
    best, severe = None, []
    for line in ax.lines:
        label = line.get_label()
        if line is total or line is data or label.startswith("_") or label == "reference fit":
            continue
        heights = sample(line)
        valid = (counts > 0) & (fitted >= 0) & np.isfinite(centers + heights + fitted + counts) & (heights >= 0)
        ratio = np.divide(heights, np.maximum(fitted, counts), out=np.full(len(fitted), -1.0), where=valid)
        scores = np.minimum.reduce([ratio[:-2], ratio[1:-1], ratio[2:]])
        i = int(np.argmax(scores))
        if scores[i] < 0:
            continue
        values = (label, centers, heights, fitted, counts, errors, scores)
        if best is None or scores[i] > best["min_ratio"]:
            best = component_window(*values, i, i, i)
        idx = np.flatnonzero(scores >= 2)
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            if len(run):
                supported = run
                if errors is not None:
                    excess = (errors > 0) & (heights - np.maximum(counts, fitted) >= 3 * errors)
                    supported = run[(excess[:-2] & excess[1:-1] & excess[2:])[run]]
                    if not len(supported):
                        supported = run
                severe.append(component_window(*values, run[0], run[-1], supported[np.argmax(scores[supported])]))
    if best is None:
        return None
    deficit = []
    if errors is not None:
        pull = np.divide(counts - fitted, errors, out=np.zeros(len(fitted)), where=errors > 0)
        pull[~np.isfinite(pull)] = 0
        scores = np.minimum.reduce([pull[:-2], pull[1:-1], pull[2:]])
        i = int(np.argmax(scores))
        if scores[i] >= 2:
            sl = slice(i, i + 3)
            deficit = np.column_stack((centers[sl], fitted[sl], counts[sl], errors[sl])).tolist()
    return {**best, "severe_windows": severe, "deficit_bins": deficit}


def capture(fig, filename):
    stem = Path(filename).stem
    if not fig.axes:
        return None
    if re.search(r"(?:^|_)m_", stem):
        return mass_window(fig.axes[0])
    if stem.endswith("dalitz_pull"):
        match = re.search(r"Nbins\s*=\s*([\d.]+)/(\d+)", fig.axes[0].get_title())
        if match:
            ax = fig.axes[0]
            result = {"chi2": float(match[1]), "nbins": int(match[2])}
            # tf-pwa draws one rectangle per adaptive bin and a continuous colorbar.
            # The inverse colour lookup is approximate to one colormap level.
            if len(fig.axes) > 1 and len(ax.patches) == result["nbins"]:
                scale = next((c for c in fig.axes[-1].collections if c.get_array() is not None), None)
                if scale is not None and scale.norm.vmin is not None and scale.norm.vmax is not None:
                    levels = np.linspace(0, 1, scale.cmap.N)
                    colours = scale.cmap(levels)[:, :3]
                    cells = []
                    for rect in ax.patches:
                        index = np.argmin(np.sum((colours - rect.get_facecolor()[:3]) ** 2, axis=1))
                        x, y = rect.get_xy()
                        cells.append([float(x), float(x + rect.get_width()), float(y), float(y + rect.get_height()),
                                      round(float(scale.norm.inverse(levels[index])), 2)])
                    result.update(axes=[ax.get_xlabel(), ax.get_ylabel()], approximate_pull_cells=cells)
            return result
    return None


def main():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure
    from unittest.mock import patch

    original = Figure.savefig
    measurements = Path(sys.argv[1])
    sys.argv = sys.argv[2:]

    def save(fig, filename, *args, **kwargs):
        result = original(fig, filename, *args, **kwargs)
        if isinstance(filename, (str, Path)) and Path(filename).suffix.lower() == ".png":
            try:
                evidence = capture(fig, filename)
                if evidence is not None:
                    digest = hashlib.sha256(Path(filename).read_bytes()).hexdigest()
                    measurements.mkdir(parents=True, exist_ok=True)
                    write_json(measurements / f"{digest}.json", evidence)
            except (OSError, AttributeError, IndexError, TypeError, ValueError, ArithmeticError) as exc:
                print(f"Warning: projection readings unavailable for {filename}: {exc}", file=sys.stderr)
        return result

    with patch.object(Figure, "savefig", save):
        runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
