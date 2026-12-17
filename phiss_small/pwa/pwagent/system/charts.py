"""Convert measured samples to binned PNGs on the System side only."""
from pathlib import Path

import numpy as np

from pwagent.system.utils import read_yaml


def numeric_file(directory, name, columns):
    # The deployed config uses absolute Linux filenames; --data-dir locates the same files locally.
    path = directory / Path(name).name
    text = path.read_text(encoding="utf-8-sig")
    rows = [line.partition("#")[0].strip() for line in text.splitlines()]
    rows = [line for line in rows if line]
    if not rows:
        raise ValueError(f"Empty source data file: {path}")
    data = np.loadtxt(rows, ndmin=2)
    if data.shape[1] != columns or not np.isfinite(data).all():
        raise ValueError(f"Expected {columns} finite values per row in {path}")
    return data


def initial_charts(directory, config, destination):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    destination.mkdir(parents=True, exist_ok=True)
    directory = Path(directory).resolve(strict=True)
    data = read_yaml(config)["data"]
    order = data["dat_order"]
    if sorted(order) != ["km", "kp", "phi"]:
        raise ValueError(f"Unexpected phiss dat_order: {order}")
    groups = data["data"]
    if isinstance(groups, str):
        groups = [groups]
    if not groups:
        raise ValueError(f"No measured data configured in {config}")
    if not isinstance(groups[0], list):
        groups = [groups]
    weights = data.get("data_weight")
    if not isinstance(weights, list):
        weights = [weights] * len(groups)
    if len(weights) != len(groups):
        raise ValueError("Expected one data_weight specification per measured sample")

    charts = []
    for files, weight in zip(groups, weights, strict=True):
        parts = [numeric_file(directory, name, 4) for name in files]
        # tf-pwa can store the three particles in one file or split them across files.
        count, remainder = divmod(sum(map(len, parts)), len(order))
        if not count or remainder or any(len(v) % count for v in parts):
            raise ValueError(f"Inconsistent four-momentum counts in {files}")
        events = np.concatenate([v.reshape(count, -1, 4) for v in parts], axis=1)
        if isinstance(weight, str):
            values = numeric_file(directory, weight, 1)
            values = values[:, 0]
            if len(values) != count:
                raise ValueError(
                    f"{weight}: expected {count} event weights, found {len(values)}"
                )
        else:
            constant = 1.0 if weight is None else float(weight)
            values = np.full(count, constant)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite event weight")
        fig = Figure(figsize=(13, 7.6), constrained_layout=True)
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, 3)
        labels = ("phi K+", "phi K-", "K+ K-")
        masses = []
        for j, (a, b) in enumerate((("phi", "kp"), ("phi", "km"), ("kp", "km"))):
            pair = events[:, order.index(a)] + events[:, order.index(b)]
            m2 = pair[:, 0]**2 - np.sum(pair[:, 1:]**2, axis=1)
            if np.any(m2 < -1e-8):
                raise ValueError(f"Unphysical {a}+{b} mass in {files}")
            mass = np.sqrt(np.maximum(m2, 0))
            masses.append(mass)
            yields, edges = np.histogram(mass, bins=60, weights=values)
            variance, _ = np.histogram(mass, bins=edges, weights=values**2)
            ax = axes[0, j]
            ax.errorbar((edges[:-1]+edges[1:])/2, yields, yerr=np.sqrt(variance),
                        fmt="o", ms=3, color="#016763", ecolor="#528c8d")
            ax.axhline(0, color="0.6", lw=.7)
            ax.set(xlabel=f"M({labels[j]}) [GeV]", ylabel="Weighted yield / bin")
        for ax, (a, b) in zip(axes[1], ((0, 1), (0, 2), (1, 2)), strict=True):
            image = ax.hist2d(masses[a]**2, masses[b]**2, bins=30, weights=values,
                              cmap="coolwarm")
            peak = float(np.max(abs(image[0]))) or 1.
            image[-1].set_clim(-peak, peak)
            fig.colorbar(image[-1], ax=ax, shrink=.8)
            ax.set(xlabel=f"M²({labels[a]}) [GeV²]", ylabel=f"M²({labels[b]}) [GeV²]")
        fig.suptitle("Weighted invariant masses (errors = sqrt(sum w²)) and Dalitz bin yields")
        target = destination / f"initial_{len(charts)+1}.png"
        fig.savefig(target, dpi=135)
        charts.append(target)
    return charts
