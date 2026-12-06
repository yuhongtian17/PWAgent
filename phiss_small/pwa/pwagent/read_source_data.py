"""Prepare measured phiss four-momenta and weighted mass spectra for the initial GPT request."""

from pathlib import Path

import numpy as np

from analyze_api import read_yaml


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
    return data, {"file": path.name, "rows": "\n".join(rows)}


def read_source_data(directory, config):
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

    samples = []
    for files, weight in zip(groups, weights, strict=True):
        parts, inputs = [], []
        for name in files:
            vectors, source = numeric_file(directory, name, 4)
            parts.append(vectors)
            inputs.append(source)
        # tf-pwa can store the three particles in one file or split them across files.
        count, remainder = divmod(sum(map(len, parts)), len(order))
        if not count or remainder or any(len(v) % count for v in parts):
            raise ValueError(f"Inconsistent four-momentum counts in {files}")
        events = np.concatenate([v.reshape(count, -1, 4) for v in parts], axis=1)
        for source, part in zip(inputs, parts, strict=True):
            source["rows_per_event"] = len(part) // count
        if isinstance(weight, str):
            values, weight_source = numeric_file(directory, weight, 1)
            values = values[:, 0]
            if len(values) != count:
                raise ValueError(f"{weight}: expected {count} event weights, found {len(values)}")
        else:
            weight_source = 1.0 if weight is None else float(weight)
            values = np.full(count, weight_source)
        spectra = {}
        for a, b in (("phi", "kp"), ("phi", "km"), ("kp", "km")):
            pair = events[:, order.index(a)] + events[:, order.index(b)]
            m2 = pair[:, 0] ** 2 - np.sum(pair[:, 1:] ** 2, axis=1)
            if np.any(m2 < -1e-8):
                raise ValueError(f"Unphysical {a}+{b} mass in {files}; check four-vector column order")
            mass = np.sqrt(np.maximum(m2, 0))
            yields, edges = np.histogram(mass, bins=60, weights=values)
            variances, _ = np.histogram(mass, bins=edges, weights=values**2)
            spectra[f"{a}+{b}"] = {"edges_GeV": edges.tolist(), "sum_w": yields.tolist(),
                                    "sum_w2": variances.tolist()}
        samples.append({"event_count": count, "momentum_files": inputs, "event_weights": weight_source,
                        "mass_spectra": spectra})
    return {"directory": str(directory), "particle_order": order, "columns_GeV": ["E", "px", "py", "pz"],
            "samples": samples}
