"""Read-only regression check against an existing original tf-pwa scan."""
import argparse
import gc
import json
import os
from pathlib import Path
from types import SimpleNamespace

from fit import ROOT, PhaseSpace, config_for, covariance, release

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
import numpy as np

from kernel import Likelihood, fractions
from pwagent.teacher.teacher_utils import fraction_table, read_trials, scan_members


def replay(folder, phase, config):
    cfg = config_for(config, folder/"States.yaml")
    try:
        result = json.loads((folder/"final_params.json").read_text())
        obj = Likelihood(cfg)
        cfg.set_params(result["value"])
        x = np.array(cfg.vm.get_all_val(True))
        assert len(x) == result["status"]["Ndf"]
        value, grad = obj(x)
        reference, derivative = obj.fcn.nll_grad({})
        ref_cov = np.load(folder/"error_matrix.npy", allow_pickle=False)
        cov = covariance(obj, x)
        assert list(result["error"]) == obj.coef.names
        values, errors = fractions(obj.coef, x, phase.subset(obj.coef), cov)
        diffs = [abs(value-result["status"]["NLL"]), abs(value-reference),
                 max(abs(grad-derivative), default=0.)]
        for data, file in ((values, "fit_frac.csv"), (errors, "fit_frac_err.csv")):
            table = fraction_table(folder/file)
            assert len(data) == len(table)
            diffs.append(max(abs(val-table[tuple(sorted(key)) if isinstance(key,tuple)
                                          else (key,key)]) for key,val in data.items()))
        diffs.append(np.linalg.norm(cov-ref_cov) / max(np.linalg.norm(ref_cov), 1.e-30))
        return diffs
    finally:
        release(cfg)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--scan", type=Path, help="Compare independent minima instead of replaying")
    args = p.parse_args()
    records = []
    if not args.scan:
        config = ROOT/"config/config_phiss.yaml"
        phase = PhaseSpace(SimpleNamespace(config=config, all_file=ROOT/"config/States_phiss_all.yaml"))
    for folder, member in scan_members(args.reference):
        if args.scan:
            other = args.scan / member["id"]
            assert (other/"States.yaml").read_bytes() == (folder/"States.yaml").read_bytes()
            a,b = [json.loads((d/"final_params.json").read_text())["status"] for d in (folder,other)]
            assert a["success"] and b["success"] and a["Ndf"] == b["Ndf"]
            assert {s.name for s in (folder/"figure").glob("*.png")} == {
                s.name for s in (other/"figure").glob("*.png")}
            assert read_trials(other)[0]["reported"] == 25
            assert np.isfinite(np.load(other/"error_matrix.npy",allow_pickle=False)).all()
            assert abs(sum(fraction_table(other/"fit_frac.csv").values())-1.) < 1e-7
            diff = [b["NLL"]-a["NLL"]]
        else:
            diff = replay(folder,phase,config)
            gc.collect()
        print(member["id"], *diff, flush=True)
        records.append(diff)
    arr = np.abs(records)
    print("count",len(arr),"max_abs",arr.max(0),"median_abs",np.median(arr,axis=0))
    if not args.scan:
        # Saved NLL, live NLL, gradient, fractions, propagated errors, relative covariance norm.
        np.testing.assert_array_less(arr.max(0), [1.e-7,1.e-7,1.e-6,1.e-7,1.e-6,1.e-5])


if __name__ == "__main__":
    main()
