#!/usr/bin/env python3
"""Collect likelihoods, significances and mass projections from an add/drop scan."""

import argparse
import json
import re
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pwagent.system.significance import compare


def load_final_params(path: Path):
    try:
        with path.open(encoding="utf-8") as stream:
            status = json.load(stream)["status"]
        if status["success"]:
            return True, float(status["NLL"]), int(status["Ndf"])
    except (OSError, KeyError, TypeError, ValueError):
        pass
    return False, None, None


def copy_m_projections(job_root: Path,
                       combo_ids: List[str],
                       mode_label: str) -> None:
    """
    从每个 combo_xxxx/figure 中把 m_*.png 拷贝出来，放到：
        job_root / f"plots_{mode_label}_m"
    并在文件名加上 combo_id 前缀，例如：
        combo_0328_m_kk.png
    """
    if not combo_ids:
        print(f"[INFO] no combo ids provided to copy_m_projections (mode={mode_label})")
        return

    out_dir = job_root / f"plots_{mode_label}_m"
    out_dir.mkdir(parents=True, exist_ok=True)

    n_copied = 0
    for cid in combo_ids:
        cdir = job_root / cid / "figure"
        if not cdir.is_dir():
            continue
        for png in cdir.glob("m_*.png"):
            new_name = f"{cid}_{png.name}"
            dst = out_dir / new_name
            try:
                dst.write_bytes(png.read_bytes())
                n_copied += 1
            except Exception as e:
                print(f"[WARN] failed to copy {png} -> {dst}: {e}")

    print(f"[OK] copied {n_copied} m_*.png into {out_dir} (mode={mode_label})")


# ============================================================
# DROP / ADD 模式分析（tf_pwa 显著性 + 自动 delta_ndf）
# ============================================================

def analyze_drop_add_mode(job_root: Path, mode: str, channel: Optional[str] = None) -> None:
    """Use the same signed likelihood ratio and review flags as both scan drivers."""
    with (job_root / "combos.txt").open(encoding="utf-8") as manifest:
        combos = [
            line.rstrip("\n").split("\t", 3) for line in manifest
            if line.strip() and not line.startswith("#")
        ]

    baseline_dir = job_root / "combo_0000"
    base_success, base_NLL, base_Ndf = load_final_params(baseline_dir / "final_params.json")
    if not base_success:
        raise SystemExit(f"[ERR] Invalid or failed baseline fit in {baseline_dir}")

    records = []

    for combo_id, kind, target, _ in combos:
        success, NLL, Ndf = load_final_params(job_root / combo_id / "final_params.json")
        if not success:
            records.append({
                "combo_id": combo_id,
                "success": 0,
                "NLL": np.nan,
                "Ndf": np.nan,
                "delta_ndf": np.nan,
                "Delta2lnL": np.nan,
                "Z": np.nan,
                "state_diff": "",
            })
            continue

        if kind == "baseline":
            records.append({
                "combo_id": combo_id,
                "success": 1,
                "NLL": float(NLL),
                "Ndf": float(Ndf),
                "delta_ndf": 0,
                "Delta2lnL": 0.0,
                "Z": 0.0,
                "state_diff": "(baseline)",
            })
            continue

        label = ("-" if mode == "drop" else "+") + target
        result = compare(dict(success=True, nll=base_NLL, free_parameters=base_Ndf),
                         dict(success=True, nll=NLL, free_parameters=Ndf), mode, "fast")
        records.append({
            "review_reason": result["reason"],
            "combo_id": combo_id,
            "success": 1,
            "NLL": float(NLL),
            "Ndf": float(Ndf),
            "delta_ndf": result["delta_ndf"],
            "Delta2lnL": 2 * result["delta_nll"] if result["delta_nll"] is not None else np.nan,
            "Z": result["sigma"] if result["sigma"] is not None else np.nan,
            "state_diff": label,
        })

    # ---- Write CSVs ----
    df = pd.DataFrame(records)
    raw_csv = job_root / "raw_results.csv"
    df.to_csv(raw_csv, index=False)
    print(f"[OK] wrote raw results to {raw_csv}")

    out_combo = job_root / "results_drop_add.csv"
    df.sort_values(by=["combo_id"], inplace=True)
    df.to_csv(out_combo, index=False)
    print(f"[OK] wrote per-combo significance to {out_combo}")

    # ---- Per-state summary ----
    variants = df[(df["success"] == 1) & (df["combo_id"] != "combo_0000")].copy()
    variants["state"] = variants["state_diff"].str[1:]
    df_state = variants.groupby("state", as_index=False).agg(
        best_Delta2lnL=("Delta2lnL", "max"), best_Z=("Z", "max"), n_tests=("Z", "size")
    ).sort_values("best_Delta2lnL", ascending=False)

    out_state = job_root / "state_significance.csv"
    df_state.to_csv(out_state, index=False)
    print(f"[OK] wrote per-state significance summary to {out_state}")

    print("========== DROP/ADD STATE SIGNIFICANCE (tf_pwa) ==========")
    if df_state.empty:
        print("  (no clean +/- single-state variations found)")
    else:
        for _, r in df_state.iterrows():
            print(f"  {r['state']:<12} : best Δ(2lnL)={r['best_Delta2lnL']:8.2f}, "
                  f"best Z={r['best_Z']:6.2f}, tests={int(r['n_tests'])}")
    print("=========================================================")

    # ---- Plot per-state best Z ----
    if not df_state.empty:
        plt.figure(figsize=(8, 4.5))
        x = np.arange(len(df_state))
        plt.bar(x, df_state["best_Z"])
        plt.xticks(x, df_state["state"], rotation=60, ha="right")
        plt.ylabel("Best significance Z (tf_pwa)")
        plt.title(f"{mode.upper()} mode: per-state significance ({channel or 'channel'})")
        plt.tight_layout()
        out_png = job_root / "state_significance.png"
        plt.savefig(out_png, dpi=150)
        plt.close()
        print(f"[OK] saved state significance plot to {out_png}")

    # ---- Copy m_*.png ----
    valid_ids = sorted(df.loc[df["success"] == 1, "combo_id"].unique())
    copy_m_projections(job_root, valid_ids, mode_label=mode)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs-root", type=Path, default=Path(__file__).resolve().parents[1] / "jobs")
    parser.add_argument("--job", type=Path, help="Select one job directory under --jobs-root")
    args = parser.parse_args()
    jobs = [args.jobs_root / args.job] if args.job else sorted(
        p for p in args.jobs_root.glob("job_*") if p.is_dir() and p.name.endswith(("_add", "_drop"))
    )
    if not jobs:
        parser.error(f"no add/drop scans in {args.jobs_root}")
    for job in jobs:
        match = re.fullmatch(r"job_(.+)_(add|drop)", job.name)
        if not match or not (job / "combos.txt").is_file():
            parser.error(f"expected a job_<channel>_<add|drop> directory with combos.txt: {job}")
        channel, mode = match.groups()
        analyze_drop_add_mode(job, mode=mode, channel=channel)


if __name__ == "__main__":
    main()
