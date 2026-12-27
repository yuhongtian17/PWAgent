"""Batch driver for fixed-shape phiss fits. One persistent process per device."""
import argparse
import contextlib
import gc
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tool.fit_witherr_fs import clear_fit_results
from pwagent.system.json_writer import write_json


def config_for(path, states):
    from tf_pwa.config_loader import ConfigLoader
    from tf_pwa.experimental import extra_amp  # register the configured line shapes

    cfg = ConfigLoader(str(path), share_dict={
        "./States.yaml": str(states),
        "./Resonances.yaml": str(path.with_name("Resonances.yaml")),
    })
    cfg.get_amplitude()
    return cfg


def release(cfg):
    import matplotlib.pyplot as plt
    plt.close("all")
    for f in (cfg.get_data, cfg.get_amplitude, cfg._get_model, cfg.data.get_data):
        f.cache_clear()


class PhaseSpace:
    """Unweighted no-efficiency Gram matrix, shared within this invocation only."""
    def __init__(self, args):
        import numpy as np
        from kernel import Couplings, basis, gram

        cfg = config_for(args.config, args.all_file)
        self.blocks = Couplings(cfg).blocks
        data = cfg.data
        files = data.get_data_file("phsp_noeff")
        if not files or "phsp_noeff_weight" in cfg.config["data"]:
            raise ValueError("Expected one unweighted phsp_noeff sample")
        p = data.load_p4(files)
        n = len(next(iter(p.values())))
        self.matrix = 0.
        for i in range(0, n, 30000):
            chunk = {k: v[i:i+30000] for k,v in p.items()}
            extra = data.load_extra_var(min(30000, n-i))
            sample = data.cal_angle(chunk, data_type="phsp_noeff", **extra)
            self.matrix += gram(basis(sample))
            del sample
        if not np.isfinite(self.matrix).all():
            raise ValueError("Nonfinite phase space matrix")
        release(cfg)

    def subset(self, coef):
        import numpy as np
        cols = np.concatenate([self.blocks[name] for name in coef.blocks])
        return self.matrix[np.ix_(cols, cols)]


def optimize(cfg, objective, interval):
    import numpy as np
    from scipy.optimize import minimize
    from tf_pwa.fit import FitResult

    vm = cfg.vm
    best = None
    endpoints = []
    for trial in range(1, 26):
        if trial > 1:
            cfg.reinit_params()
        start = np.array(vm.get_all_val(True))
        if trial == 1:
            # Fail closed if any unsupported configuration changes the likelihood.
            f, g = objective(start)
            f0, g0 = objective.fcn.nll_grad({})
            np.testing.assert_allclose(f, f0, rtol=1e-9, atol=1e-8)
            np.testing.assert_allclose(g, g0, rtol=1e-8, atol=1e-8)
        count = 0

        def progress(intermediate_result):
            nonlocal count
            count += 1
            if interval and count % interval == 0:
                print(f"[fast_tf_pwa] fit {trial} iter {count}/5000 nll {intermediate_result.fun:.10g}")

        if len(start):
            s = minimize(objective, start, method="BFGS", jac=True, callback=progress,
                         options={"maxiter": 5000, "gtol": 1e-3})
            x, value, success = s.x, s.fun, bool(s.success and np.isfinite(s.fun))
            print(f"Iterations: {s.nit}, message: {s.message}")
        else:
            x = start
            value = objective(x)[0]
            success = bool(np.isfinite(value))
        print(f"Fit {trial}/25: success={success}, NLL={value}", flush=True)
        # Raw optimizer coordinates in trainable_vars order, before phase normalization.
        endpoints.append({
            "index": trial, "success": bool(success),
            "nll": float(value) if np.isfinite(value) else None,
            "iterations": int(s.nit) if len(start) else 0,
            "message": str(s.message) if len(start) else "No free parameters",
            "values": [float(v) if np.isfinite(v) else None for v in x],
        })
        if success and (best is None or value < best.min_nll):
            vm.set_trans_var(x)
            vm.standard_complex()
            best = FitResult(objective.fcn.get_params(), objective.fcn, value, ndf=len(x))
    write_json(Path("endpoints.json"), {
        "coordinates": "optimizer_before_standard_complex",
        "names": objective.coef.names, "starts": endpoints,
    })
    if best is not None:
        cfg.set_params(best.params)
    return best


def covariance(obj, x):
    """Use the same positive-definiteness policy as tf-pwa's cal_hesse_error."""
    import numpy as np
    from tf_pwa.applications import check_positive_definite, force_pos_def

    if not len(x):
        return np.empty((0, 0))
    h = obj.hessian(x)
    cov = np.linalg.inv(h)
    if not check_positive_definite(cov):
        cov = force_pos_def(h)
    if not np.isfinite(cov).all():
        raise FloatingPointError("Nonfinite covariance")
    return cov


def run_fit(args, states, phase):
    import numpy as np
    from kernel import Likelihood, fractions
    from tf_pwa.utils import save_frac_csv

    cfg = config_for(args.config, states)
    try:
        obj = Likelihood(cfg)
        best = optimize(cfg, obj, args.print_iter)
        if best is None:
            print("No converged fit with a finite NLL in 25 attempts")
            return False
        print(f"Selected NLL={best.min_nll}, Ndf={best.ndf}")
        x = np.array(cfg.vm.get_all_val(True))
        np.testing.assert_allclose(obj(x)[0], best.min_nll, rtol=1e-9, atol=1e-8)
        cov = covariance(obj, x)
        best.set_error(dict(zip(obj.coef.names, np.sqrt(abs(cov.diagonal())))))
        np.save("error_matrix.npy", cov)
        np.savetxt("error_matrix.txt", cov, header=" ".join(best.error))
        values, errors = fractions(obj.coef, x, phase.subset(obj.coef), cov)
        save_frac_csv("fit_frac.csv", values)
        save_frac_csv("fit_frac_err.csv", errors)
        cfg.plot_partial_wave(best, prefix="figure/", plot_pull=True, single_legend=True)
        best.save_as("final_params.json")
        return True
    finally:
        release(cfg)


def worker(args, tasks):
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    os.environ["MPLBACKEND"] = "Agg"
    sys.path.insert(0, str(args.tf_pwa_root))
    import numpy as np
    import tensorflow as tf
    import traceback

    if args.shard and not tf.config.list_physical_devices("GPU"):
        raise RuntimeError(f"No visible GPU on shard {args.shard[0]}")
    if args.seed is not None:
        tf.keras.utils.set_random_seed(args.seed)
    start = time.monotonic()
    phase = PhaseSpace(args)
    print(f"Phase-space matrix ready in {time.monotonic()-start:.2f}s", flush=True)
    gc.collect()
    failed = False
    for states, directory in tasks:
        directory.mkdir(parents=True, exist_ok=True)
        clear_fit_results(directory)
        print("Fitting", directory, flush=True)
        t = time.monotonic()
        with (directory / "fit.log").open("w", encoding="utf-8") as log, \
                contextlib.redirect_stdout(log), contextlib.redirect_stderr(log), \
                contextlib.chdir(directory):
            print(f"fast_tf_pwa: {states}, device={os.environ.get('CUDA_VISIBLE_DEVICES', 'default')}")
            try:
                if not run_fit(args, states, phase):
                    failed = True
            except (np.linalg.LinAlgError, FloatingPointError):
                traceback.print_exc()
                failed = True
            except Exception:
                traceback.print_exc()
                raise
        gc.collect()
        print(f"Finished {directory.name} in {time.monotonic()-t:.2f}s", flush=True)
    print(f"Batch elapsed {time.monotonic()-start:.2f}s", flush=True)
    return int(failed)


def main():
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tf-pwa-root", type=Path, default=ROOT.parents[1]/"tf-pwa")
    p.add_argument("--config", type=Path, default=ROOT/"config/config_phiss.yaml")
    p.add_argument("--all-file", type=Path, default=ROOT/"config/States_phiss_all.yaml")
    p.add_argument("--states-file", type=Path, action="append")
    p.add_argument("--output-dir", type=Path, action="append")
    p.add_argument("--jobs-root", type=Path)
    p.add_argument("--print-iter", type=int, default=100)
    p.add_argument("--seed", type=int)
    p.add_argument("--gpus", default="")
    p.add_argument("--shard", type=int, nargs=2, help=argparse.SUPPRESS)
    args = p.parse_args()
    for name in ("config", "tf_pwa_root", "all_file"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    if args.jobs_root:
        from pwagent.teacher.teacher_utils import scan_members
        if args.states_file or args.output_dir:
            p.error("Pass either a prepared scan or individual fits")
        tasks = [(d/"States.yaml", d) for d,m in scan_members(args.jobs_root.resolve())
                 if any(m["states"].values())]
    else:
        if not args.states_file or len(args.states_file) != len(args.output_dir or []):
            p.error("Each --states-file requires one --output-dir")
        tasks = [(s.resolve(strict=True), d.resolve()) for s,d in zip(args.states_file,args.output_dir)]
    if len(set(d for _,d in tasks)) != len(tasks) or args.print_iter < 0:
        p.error("Require independent output folders and a nonnegative print interval")
    if args.shard:
        i,n = args.shard
        tasks = tasks[i::n]
        if args.seed is not None:
            args.seed += i
    elif args.gpus:
        ids = args.gpus.split(",")
        if not all(i.isdecimal() for i in ids) or len(ids) != len(set(ids)):
            p.error("--gpus needs distinct comma-separated GPU indices")
        n = min(len(tasks),len(ids))
        procs = [subprocess.Popen([sys.executable,"-Bu",*sys.argv,"--shard",str(i),str(n)],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)) for i,gpu in enumerate(ids[:n])]
        codes = [proc.wait() for proc in procs]
        return max((c if c >= 0 else 128-c for c in codes), default=0)
    return worker(args,tasks)


if __name__ == "__main__":
    sys.exit(main())
