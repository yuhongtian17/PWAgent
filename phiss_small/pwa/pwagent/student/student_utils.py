"""Read only derived fit products and local seed configurations."""
from warnings import warn

import numpy as np
from pwagent.system.utils import expand, read_yaml
from pwagent.teacher.teacher_utils import original_plot, read_trials


def read_source(path, name, uncvg_thr):
    document, images = None, []
    if path.parent.name == "figure":
        images.extend(original_plot(path, name))
    elif path.name == "fit.log":
        starts, _ = read_trials(path.parent, include_starts=True, uncvg_thr=uncvg_thr)
        document = {"random_starts": starts}
        metric = path.with_name("significance.json")
        if metric.is_file() and not metric.is_symlink():
            from pwagent.system.utils import read_json
            document["significance"] = read_json(metric)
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
    elif path.name in ("fit_frac.csv", "fit_frac_err.csv", "final_params.json", "endpoints.json", "significance.json"):
        document = path.read_text(encoding="utf-8-sig")
    else:
        raise ValueError(f"Unsupported derived product: {name}")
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
