"""Prepare measured phiss four-momenta and weighted mass spectra for the initial GPT request."""

from pathlib import Path
from warnings import warn

import numpy as np
from pwagent.system.utils import expand, read_yaml
from pwagent.teacher.teacher_utils import original_plot, read_trials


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
                raise ValueError(
                    f"{weight}: expected {count} event weights, found {len(values)}"
                )
        else:
            weight_source = 1.0 if weight is None else float(weight)
            values = np.full(count, weight_source)
        spectra = {}
        for a, b in (("phi", "kp"), ("phi", "km"), ("kp", "km")):
            pair = events[:, order.index(a)] + events[:, order.index(b)]
            m2 = pair[:, 0] ** 2 - np.sum(pair[:, 1:] ** 2, axis=1)
            if np.any(m2 < -1e-8):
                raise ValueError(
                    f"Unphysical {a}+{b} mass in {files}; check four-vector column order"
                )
            mass = np.sqrt(np.maximum(m2, 0))
            yields, edges = np.histogram(mass, bins=60, weights=values)
            variances, _ = np.histogram(mass, bins=edges, weights=values**2)
            spectra[f"{a}+{b}"] = {
                "edges_GeV": edges.tolist(),
                "sum_w": yields.tolist(),
                "sum_w2": variances.tolist(),
            }
        samples.append(
            {
                "event_count": count,
                "momentum_files": inputs,
                "event_weights": weight_source,
                "mass_spectra": spectra,
            }
        )
    return {
        "directory": str(directory),
        "particle_order": order,
        "columns_GeV": ["E", "px", "py", "pz"],
        "samples": samples,
    }


def read_source(path, name, cvg_thr):
    document, images = None, []
    if path.parent.name == "figure":
        images.extend(original_plot(path, name))
    elif path.name == "fit.log":
        starts, _ = read_trials(path.parent, include_starts=True, cvg_thr=cvg_thr)
        size = path.stat().st_size
        document = {"random_starts": starts, "size_bytes": size}
        with path.open("rb") as stream:
            if size <= 16384:
                document["text"] = stream.read().decode("utf-8", errors="replace")
            else:
                document["first_8_KiB"] = stream.read(8192).decode(
                    "utf-8", errors="replace"
                )
                stream.seek(-8192, 2)
                document["last_8_KiB"] = stream.read().decode("utf-8", errors="replace")
    elif path.name.startswith("error_matrix."):
        try:
            matrix = (
                np.load(path, allow_pickle=False)
                if path.suffix == ".npy"
                else np.loadtxt(path, ndmin=2)
            )
            if matrix.size <= 400:
                document = {
                    "shape": list(matrix.shape),
                    "entries": np.where(np.isfinite(matrix), matrix, None).tolist(),
                }
            else:
                diag = matrix.diagonal()
                pairs = np.triu_indices_from(matrix, 1)
                scale = np.sqrt(np.maximum(diag, 0))
                denom = scale[pairs[0]] * scale[pairs[1]]
                corr = np.divide(
                    matrix[pairs], denom, out=np.zeros_like(denom), where=denom > 0
                )
                indices = np.argsort(np.where(np.isfinite(corr), abs(corr), 0))[-12:][
                    ::-1
                ]
                document = {
                    "shape": list(matrix.shape),
                    "all_finite": bool(np.isfinite(matrix).all()),
                    "largest_correlations": [
                        [int(pairs[0][i]), int(pairs[1][i]), float(corr[i])]
                        for i in indices
                        if np.isfinite(corr[i])
                    ],
                }
        except (ValueError, TypeError, EOFError) as exc:
            document = {"read_error": str(exc)}
    else:
        document = path.read_text(encoding="utf-8-sig")
    return document, images


def seed_model(path, names):
    supplied = read_yaml(path)
    catalog = expand(names)
    for group, values in supplied.items():
        if group not in catalog:
            warn(f"Skipping unknown seed group {group}", stacklevel=2)
            continue
        if values is None:
            supplied[group] = []
            continue
        if not isinstance(values, list):
            raise ValueError(f"{path}: {group} must be a list")
        for value in values:
            if value not in catalog[group]:
                warn(f"Skipping unknown {group} seed wave {value!r}", stacklevel=2)
    model = []
    for i, name in enumerate(names, 1):
        if name.endswith("p/m"):
            positive = name[:-2] in supplied.get("kstp", [])
            negative = name[:-3] + "m" in supplied.get("kstm", [])
            if positive != negative:
                warn(f"Skipping unpaired seed wave {name}", stacklevel=2)
            if positive and negative:
                model.append(i)
        elif name in supplied.get("kk", []):
            model.append(i)
    if not model:
        raise ValueError(f"No valid candidate waves in {path}")
    return model
