#!/usr/bin/env python3
"""Fit one state configuration and write its uncertainties and projections."""

import argparse
import math
import os
import sys
from pathlib import Path


def clear_fit_results(directory):
    """Discard products of the preceding fit before reusing its output directory."""
    products = [directory / name for name in (
        "final_params.json", "error_matrix.npy", "error_matrix.txt",
        "fit_frac.csv", "fit_frac_err.csv", "endpoints.json", "significance.json",
    )]
    if not any(path.is_file() for path in products):
        return
    for path in products:
        path.unlink(missing_ok=True)
    figure = directory / "figure"
    if figure.is_dir() and not figure.is_symlink():
        for path in figure.glob("*.png"):
            if path.is_file():
                path.unlink()


def best_fit(config, print_iter):
    best = None
    for trial in range(1, 26):
        if trial > 1:
            config.reinit_params()
        print(f"Fit {trial}/25", flush=True)
        result = config.fit(method="BFGS", maxiter=5000, print_iter=print_iter)
        print(f"Fit {trial}/25: success={result.success}, NLL={result.min_nll}")
        if result.success and math.isfinite(result.min_nll):
            if best is None or result.min_nll < best.min_nll:
                best = result

    if best is None:
        raise RuntimeError("No converged fit with a finite NLL in 25 attempts")
    config.set_params(best.params)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tf-pwa-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--states-file", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--print-iter", type=int, required=True)
    args = parser.parse_args()

    config_file = args.config.resolve(strict=True)
    states_file = args.states_file.resolve(strict=True)
    root = args.tf_pwa_root.resolve(strict=True)
    output_dir = args.output_dir.resolve()
    clear_fit_results(output_dir)
    print(f"Python: {sys.executable}\ntf-pwa: {root}\nConfig: {config_file}")
    print(f"States: {states_file}\nOutput: {output_dir}\nPrint interval: {args.print_iter}")
    sys.path.insert(0, str(root))

    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    from tf_pwa.config_loader import ConfigLoader
    from tf_pwa.experimental import extra_amp  # Registers spline models in Resonances.yaml.
    from tf_pwa.utils import save_frac_csv

    # tf-pwa writes its Hessian and figures relative to the working directory.
    os.chdir(output_dir)
    config = ConfigLoader(
        str(config_file),
        share_dict={
            "./States.yaml": str(states_file),
            "./Resonances.yaml": str(config_file.with_name("Resonances.yaml")),
        },
    )
    result = best_fit(config, args.print_iter)
    print(f"Selected NLL={result.min_nll}, Ndf={result.ndf}")
    result.set_error(config.get_params_error(result, batch=13000))
    covariance = config.inv_he
    if result.ndf == 0:
        # tf-pwa returns no Hessian for a model with no free parameters.
        covariance = np.empty((0, 0))
    np.save("error_matrix.npy", covariance)
    np.savetxt("error_matrix.txt", covariance, header=" ".join(result.error))

    fractions, errors = config.cal_fitfractions(result, config.get_phsp_noeff())
    if result.ndf == 0:
        errors = dict.fromkeys(fractions, 0.0)
    save_frac_csv("fit_frac.csv", fractions)
    save_frac_csv("fit_frac_err.csv", errors)
    config.plot_partial_wave(result, prefix="figure/", plot_pull=True, single_legend=True)
    result.save_as("final_params.json")


if __name__ == "__main__":
    main()
