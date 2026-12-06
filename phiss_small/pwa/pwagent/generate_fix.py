#!/usr/bin/env python3
"""Perform one analysis round and its requested fit or final selection."""

import argparse
import math
import subprocess
import sys
from pathlib import Path

import yaml

from analyze_api import (DEFAULT_API_KEY, add_api_options, archive_audit, ask, atomic_output,
                          audit_answer, audit_file, read_yaml, write_json)
from read_fit_product import (DEFAULT_CVG_THR, GROUPS, compare_fits, fit_outcome, plot_messages,
                              plot_paths, read_fit_product, scan_evidence, scan_members, state_edits)
from launch_fit import (PWA_DIR, add_fit_options, completed_review, ordered_review_edits, review_combinations,
                        review_plan_file, run_combine, run_review, run_single)
from generate_fix_prompt import BEST, MODES, PLAN_REVIEW, REASSESS, analysis_prompt, selection_prompt
from read_source_data import read_source_data
from termination_prompt import baseline_assessment, scan_assessment
from trajectory import Trajectory, complete_scan, read_states, state_file, state_key, workflow_lock


def required_text(answer, field):
    if not isinstance(answer, dict) or not isinstance(answer.get(field), str) or not answer[field].strip():
        raise ValueError(f"Provide a nonempty {field}")


def normalize(states, catalog):
    if not isinstance(states, dict) or set(states) != set(GROUPS):
        raise ValueError(f"states must contain exactly {GROUPS}")
    ordered = {}
    for group in GROUPS:
        names = states[group]
        if not isinstance(names, list) or not all(isinstance(n, str) and n in catalog[group] for n in names):
            raise ValueError(f"Invalid catalog names in {group}")
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate in {group}")
        ordered[group] = [n for n in catalog[group] if n in names]
    pos, neg = states["kstp"], states["kstm"]
    if (not all(n.endswith("p") for n in pos) or not all(n.endswith("m") for n in neg)
            or {n[:-1] for n in pos} != {n[:-1] for n in neg}):
        raise ValueError("Select matching charge partners")
    if not any(ordered.values()):
        raise ValueError("Choose a nonempty model")
    return ordered


def check_selection(answer, mode, catalog, journal, required_edits):
    required_text(answer, "rationale")
    states = normalize(answer.get("states"), catalog)
    if mode == "single_init":
        for group in GROUPS:
            total = len(catalog[group])
            if not total // 2 <= len(states[group]) <= (total + 1) // 2:
                raise ValueError(f"Select {total // 2} to {(total + 1) // 2} entries in {group}")
    if mode == "single_judge" and state_key(states) in journal.seen():
        raise ValueError("This combination has already been fitted; choose a new model")
    if mode == "combine_judge":
        for group, names in states.items():
            missing = set(required_edits["add"][group]).difference(names)
            retained = set(required_edits["drop"][group]).intersection(names)
            if missing or retained:
                raise ValueError(f"Apply the scan verdicts in {group}: "
                                 f"missing required additions {sorted(missing)}, "
                                 f"still present after required removals {sorted(retained)}")
        used = {state_key(s) for s in journal.data["scanned_baselines"]}
        used.update(state_key(r["selection"]["states"]) for r in journal.rounds
                    if r.get("directory", "").startswith("jobs_"))
        if state_key(states) in used:
            raise ValueError("Choose a configuration never used as a full add/drop scan baseline")
    return states


def concise(states, fit):
    stats = fit["random_starts"]
    record = {k: fit[k] for k in ("success", "outcome", "nll", "free_parameters", "aic")}
    record.update(states=states, failed=stats["failed"], expected=stats["expected"], reported=stats["reported"],
                  starts_at_best_nll=stats["starts_at_best_nll"])
    if fit["covariance"]:
        record["covariance"] = fit["covariance"]
    if fit["fractions"]:
        record["diagonal_sum"] = fit["fractions"]["diagonal_sum"]
        record["largest_cancellations"] = fit["fractions"]["largest_cancellations"][:2]
    for k in ("operation", "target", "comparison", "baseline_id"):
        if k in fit:
            record[k] = fit[k]
    return record


def scan_candidates(records, baseline):
    def changed_waves(states):
        return {(group, name) for group in GROUPS for name in set(states[group]) ^ set(baseline[group])}

    original = {key: changed_waves(fit["states"]) for key, fit in records.items()
                if fit["operation"] in ("add", "drop")}
    groups = {}
    for ident, fit in records.items():
        if fit["operation"] == "baseline":
            continue
        matches = groups.setdefault(state_key(fit["states"]), [])
        matches.append(ident)
        fit["decision_id"] = matches[0]
        if fit["operation"] == "review":
            changes = changed_waves(fit["states"])
            fit["source_scan_ids"] = [key for key, single in original.items() if single and single <= changes]
    return {ids[0]: ids for ids in groups.values()}


def analyze(journal, row, args, review=False):
    rd, mode, pwa = row["rd"], row["mode"], journal.pwa
    prev = journal.rounds[rd - 1]
    directory = pwa / prev["directory"]
    scan = mode.startswith("combine")
    if scan:
        records, pictures = scan_evidence(directory, args.cvg_thr, include_review=review)
        catalog = read_states(pwa / "config" / "States_phiss_all.yaml")
        if not complete_scan(records, prev["selection"]["states"], catalog):
            raise ValueError(f"Incomplete one-state add/drop scan in {directory}")
        baselines = [v for v in records.values() if v["operation"] == "baseline"]
        if len(baselines) != (3 if review else 2) or any(state_key(f["states"]) != state_key(prev["selection"]["states"])
                                      for f in baselines):
            raise ValueError(f"Missing or mismatched scan baselines in {directory}")
        candidates = scan_candidates(records, prev["selection"]["states"])
        gains = {op: sorted(-fit["comparison"]["delta_aic_variant_minus_baseline"]
                            for fit in records.values() if fit["operation"] == op and fit["comparison"])
                 for op in ("add", "drop")}
        evidence = {"scan": records, "candidate_measurements": candidates, "one_state_aic_gains": gains}
        if review:
            evidence["review_plan"] = row["review_plan"]
            evidence["initial_assessment"] = row.get("analysis")
        prev["fits"] = {k: concise(v["states"], v) for k, v in records.items()}
    else:
        fit = read_fit_product(directory, cvg_thr=args.cvg_thr)
        paths = plot_paths(directory)
        fit["id"] = directory.name
        fit["plots"] = [p.name for p in paths]
        pictures = plot_messages(paths, directory.name, compact=False)
        evidence = {"fit": fit}
        comparisons = {}
        for prior in journal.rounds[:rd - 1]:
            if prior.get("directory", "").startswith("output_"):
                key = prior["directory"]
                old = prior["fits"][key]
                comparisons[key] = compare_fits(old, fit, old["states"], prev["selection"]["states"])
        evidence["historical_comparisons"] = comparisons
    context = {"round": rd, "mode": mode, "baseline_states": prev["selection"]["states"],
               "cvg_thr": args.cvg_thr, **evidence}

    def validate(answer):
        required_text(answer, "summary")
        if scan:
            return scan_assessment(answer, candidates, records, baselines, args.cvg_thr)
        if mode.endswith("_judge"):
            return baseline_assessment(answer, [fit], args.cvg_thr)
        return answer

    step = "review" if review else "analysis"
    suffix = "review.json" if review else "audit.json"
    path = audit_file(pwa, f"{directory.name}.{suffix}")
    prompt = analysis_prompt(mode, args.cvg_thr)
    if review:
        prompt += "\n\n" + REASSESS
    row[step] = ask(args, path, journal.data["run_id"], rd, step, prompt, context, pictures, validate)
    row["reviewed"] = directory.name
    row["analysis_cvg_thr"] = args.cvg_thr
    row[step + "_audit"] = path.relative_to(pwa).as_posix()
    journal.save()
    return row[step]


def build_review_plan(answer, edits, required_ids, baseline, catalog):
    required_text(answer, "rationale")
    groups = answer.get("joint_groups", [])
    if not isinstance(groups, list):
        raise ValueError("Provide joint_groups as an array; use [] for individual fits only")
    plan = [edits[key] for key in required_ids]
    for group in groups:
        if (not isinstance(group, list) or len(group) < 2
                or not all(isinstance(k, str) and k in edits for k in group)
                or len(set(group)) != len(group)):
            raise ValueError("Each joint group must cite at least two distinct one-state scan IDs")
        joint = {}
        for op in ("add", "drop"):
            specs = [edits[k][op] for k in group if edits[k][op] is not None]
            changes = {g: list(dict.fromkeys(s for spec in specs for s in spec[g])) for g in GROUPS}
            joint[op] = changes if any(changes.values()) else None
        plan.append(joint)
    review_combinations(plan, baseline, catalog)
    return {"rationale": answer["rationale"], "joint_groups": groups, "combos": plan}


def plan_review(journal, row, args):
    rd, pwa = row["rd"], journal.pwa
    previous = journal.rounds[rd - 1]
    baseline = read_states(state_file(pwa, rd - 1))
    catalog = read_yaml(pwa / "config" / "States_phiss_all.yaml")
    edits = {k: state_edits(baseline, fit["states"]) for k, fit in previous["fits"].items()
             if fit["operation"] in ("add", "drop")}
    required_ids = row["analysis"]["uncertain_combos"]

    def validate(answer):
        return build_review_plan(answer, edits, required_ids, baseline, catalog)

    plan_path = review_plan_file(pwa, rd - 1)
    path = audit_file(pwa, plan_path.with_suffix(".audit.json").name)
    context = {"round": rd, "mode": row["mode"], "trajectory": journal.data, "catalog": catalog,
               "baseline_states": baseline, "scan_edits": edits, "required_individual_ids": required_ids}
    answer = ask(args, path, journal.data["run_id"], rd, "plan_review", PLAN_REVIEW, context, [], validate)
    write_json(plan_path, answer["combos"])
    row.update(review_plan=answer,
               review_plan_file=plan_path.relative_to(pwa).as_posix(),
               review_plan_audit=path.relative_to(pwa).as_posix())
    journal.save()
    return answer["combos"]


def assess_scan(journal, row, args, capped):
    prior_rd = row["rd"] - 1
    resume = getattr(args, "auto_resume", False) or getattr(args, "resume", None) is not None
    completed = completed_review(journal.pwa, prior_rd, row) if resume else None
    previous = journal.rounds[prior_rd]
    if completed is not None and "analysis" not in row:
        path = audit_file(journal.pwa, f"jobs_{prior_rd}.audit.json")
        saved = audit_answer(path, row["rd"], "analysis", row["mode"])
        if (saved and saved[0]["cvg_thr"] == args.cvg_thr
                and state_key(saved[0]["baseline_states"]) == state_key(previous["selection"]["states"])):
            row.update(analysis=saved[1], analysis_cvg_thr=saved[0]["cvg_thr"],
                       analysis_audit=path.relative_to(journal.pwa).as_posix())
    if completed is not None and "analysis" in row:
        required = {state_key(previous["fits"][k]["states"]) for k in row["analysis"]["uncertain_combos"]}
        catalog = read_yaml(journal.pwa / "config" / "States_phiss_all.yaml")
        combos = review_combinations(completed, previous["selection"]["states"], catalog)
        if not required.issubset(state_key(states) for states in combos):
            completed = None
    if completed is not None:
        if "review_plan" not in row:
            plan_audit = audit_file(journal.pwa, f"States_phiss_review_{prior_rd}.audit.json")
            saved = audit_answer(plan_audit, row["rd"], "plan_review", row["mode"])
            if saved and ordered_review_edits(saved[1]["combos"]) == ordered_review_edits(completed):
                row.update(review_plan=saved[1], review_plan_audit=plan_audit.relative_to(journal.pwa).as_posix())
            else:
                row["review_plan"] = {"combos": completed, "rationale": "Recovered from completed targeted fits."}
        plan_path = review_plan_file(journal.pwa, prior_rd)
        if not plan_path.exists():
            write_json(plan_path, row["review_plan"]["combos"])
        row["review_plan_file"] = plan_path.relative_to(journal.pwa).as_posix()
    else:
        row.pop("review", None)
        row.pop("review_audit", None)
        assessment = analyze(journal, row, args)
        if capped or not assessment["uncertain_combos"]:
            return assessment
        plan = plan_review(journal, row, args)
        run_review(journal.pwa, prior_rd, plan, args)
    return analyze(journal, row, args, review=True)


def choose(journal, row, args, target, ranking):
    rd, mode, pwa = row["rd"], row["mode"], journal.pwa
    catalog = read_yaml(pwa / "config" / "States_phiss_all.yaml")
    context = {"round": rd, "mode": mode, "trajectory": journal.data}
    if ranking:
        eligible = journal.eligible(mode)
        if not eligible:
            raise ValueError(f"No assessed fits available for ranking in {mode}")
        context["eligible_sources"] = list(eligible)

        def validate(answer):
            required_text(answer, "rationale")
            if not isinstance(answer.get("source"), str) or answer["source"] not in eligible:
                raise ValueError("Select an exact eligible source from this stage")
            return answer

        prompt = BEST
    else:
        context["catalog"] = catalog
        if mode == "single_init":
            context.pop("trajectory")
            context["source_data"] = read_source_data(args.data_dir, pwa / "config" / "config_phiss.yaml")
        if mode == "combine_judge":
            context["previous_states"] = journal.rounds[rd - 1]["selection"]["states"]
            assessment = row["review"] if "review" in row else row["analysis"]
            context["required_edits"] = assessment["required_edits"]
        properties = pwa / "config" / "Resonances.yaml"
        if properties.is_file():
            res = read_yaml(properties)
            fields = ("J", "P", "mass", "m0", "width", "g0")
            context["resonances_GeV"] = {n: {k: res[n][k] for k in fields if k in res[n]}
                                         for names in catalog.values() for n in names if n in res}

        def validate(answer):
            check_selection(answer, mode, catalog, journal, context.get("required_edits"))
            return answer

        prompt = selection_prompt(mode)
    audit = audit_file(pwa, target.with_suffix(".audit.json").name)
    step = "rank" if ranking else "select"
    answer = ask(args, audit, journal.data["run_id"], rd, step, prompt, context, [], validate)
    states = eligible[answer["source"]]["states"] if ranking else normalize(answer["states"], catalog)
    return {**answer, "states": states, "method": step, "audit": audit.relative_to(pwa).as_posix()}


def output_stamp(directory):
    # Distinguish a completed interrupted run from products left in a reused output slot.
    return [(directory / name).stat().st_mtime_ns if (directory / name).is_file() else None
            for name in ("final_params.json", "fit.log")]


def summarize_fits(directory, states, cvg_thr, members=None):
    if directory.name.startswith("output_"):
        fit = read_fit_product(directory, compact=True, cvg_thr=cvg_thr)
        return {directory.name: concise(states, fit)}
    summaries = {}
    if members is None:
        members = scan_members(directory)
    for folder, member in members:
        fit = read_fit_product(folder, compact=True, cvg_thr=cvg_thr)
        summaries[f"{directory.name}/{member['id']}"] = concise(member["states"], {**member, **fit})
    return summaries


def perform_fit(journal, row, args, scan):
    rd, pwa = row["rd"], journal.pwa
    directory = pwa / (f"jobs_{rd}" if scan else f"output_{rd}")
    pending = "directory" in row
    if not pending:
        row["directory"] = directory.name
        if not scan:
            row["previous_output_stamp"] = output_stamp(directory)
        journal.save()
    if scan:
        run_combine(rd, args, pwa, resume=pending)
        states = row["selection"]["states"]
        if state_key(states) not in {state_key(s) for s in journal.data["scanned_baselines"]}:
            journal.data["scanned_baselines"].append(states)
    else:
        outcome = fit_outcome(directory)
        # A truncated new log can coexist briefly with the preceding fit's final JSON.
        # Only the artifact proving this particular outcome can establish completion.
        artifact = 0 if outcome == "fitted" else 1
        if (not pending or outcome == "incomplete"
                or output_stamp(directory)[artifact] == row["previous_output_stamp"][artifact]):
            run_single(rd, args, pwa)
    row["fits"] = summarize_fits(directory, row["selection"]["states"], args.cvg_thr)


def after_fit(mode, scan):
    if mode == "single_init":
        return "single_refine"
    return "combine_judge" if scan else "single_judge"


def has_api_key(args):
    return bool(args.api_key.strip()) and args.api_key != DEFAULT_API_KEY


def write_selection(pwa, target, selection):
    if target.is_file():
        if state_key(read_states(target)) != state_key(selection["states"]):
            raise ValueError(f"The numbered or final configuration differs from its recorded selection: {target}")
        return
    with atomic_output(target) as stream:
        if selection["method"] in ("copy_init", "copy_passed"):
            source = pwa / selection["source"]
            if state_key(read_states(source)) != state_key(selection["states"]):
                raise ValueError(f"The configuration changed after selection: {source}")
            with source.open(encoding="utf-8", newline="") as original:
                stream.write(original.read())
        else:
            yaml.safe_dump(selection["states"], stream, allow_unicode=True, sort_keys=False)


def generate_fix(rd, analysis_mode, args, journal):
    """Analyze, select and fit one round. Return the next phase or 'done'."""
    mode, pwa = analysis_mode, journal.pwa
    row = journal.begin(rd, mode)
    if "next_mode" in row:
        return row["next_mode"]
    numbered = state_file(pwa, rd)
    best = pwa / "config" / "States_phiss_fix_best.yaml"
    if "selection" not in row:
        seed = pwa / "config" / "States_phiss_fix_init.yaml"
        use_seed = mode == "single_init" and seed.is_file()
        # A failed request must not expose an old YAML as this round's decision.
        if not use_seed and not has_api_key(args):
            raise ValueError("Supply your provider key with --api-key or PWA_API_KEY")
        numbered.unlink(missing_ok=True)
        if mode == "combine_judge":
            best.unlink(missing_ok=True)
        if "analysis" in row and row["analysis_cvg_thr"] != args.cvg_thr:
            del row["analysis"]
        judge = mode.endswith("_judge")
        capped = judge and rd - row["begin_rd"] >= getattr(args, mode + "_max_rd")
        if mode == "combine_judge":
            assessment = assess_scan(journal, row, args, capped)
        elif mode != "single_init":
            assessment = row.get("analysis") or analyze(journal, row, args)
        passed = judge and assessment["passed"]
        advance = judge and (passed or capped)
        final = mode == "combine_judge" and advance
        target = best if final else numbered
        if use_seed:
            states = read_states(seed)
            selection = {"states": states, "method": "copy_init", "source": seed.relative_to(pwa).as_posix(),
                         "rationale": "Used the supplied initial configuration."}
        elif passed:
            previous = journal.rounds[rd - 1]
            selection = {"states": previous["selection"]["states"], "method": "copy_passed",
                         "source": previous["states_file"], "rationale": assessment["summary"]}
        else:
            selection = choose(journal, row, args, target, ranking=capped)
        if use_seed or passed:
            archive_audit(audit_file(pwa, target.with_suffix(".audit.json").name))
        row.update(selection=selection, states_file=target.relative_to(pwa).as_posix(), advance=advance, final=final)
        journal.save()

    write_selection(pwa, pwa / row["states_file"], row["selection"])
    if row["final"]:
        next_mode = "done"
    else:
        scan = mode == "combine_judge" or row["advance"]
        perform_fit(journal, row, args, scan)
        next_mode = after_fit(mode, scan)
    row["next_mode"] = next_mode
    journal.save()
    return next_mode


def add_options(parser):
    add_api_options(parser)
    add_fit_options(parser)
    parser.add_argument("--data-dir", "--data_dir", help="Measured event and weight directory for GPT initialization (default: phiss_small/dat)")
    parser.add_argument("--single_judge_max_rd", "--single-judge-max-rd", type=int, help="Single review limit (default 50)")
    parser.add_argument("--combine_judge_max_rd", "--combine-judge-max-rd", type=int, help="Scan review limit (default 5)")


def configure(args, journal):
    saved = journal.data.get("settings", {})
    defaults = {"single_judge_max_rd": 50, "combine_judge_max_rd": 5, "cvg_thr": DEFAULT_CVG_THR}
    for key, default in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, saved.get(key, default))
    if min(args.single_judge_max_rd, args.combine_judge_max_rd, args.print_iter) < 0:
        raise ValueError("Round limits and print interval must be nonnegative")
    if not math.isfinite(args.cvg_thr) or not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("Supply a finite cvg_thr and a finite positive timeout")
    if not args.api_model.strip():
        raise ValueError("Supply a model name")
    if args.data_dir is None:
        args.data_dir = saved.get("data_dir", journal.pwa.parent / "dat")
    args.data_dir = str(Path(args.data_dir).expanduser().resolve())
    journal.data["settings"] = {k: getattr(args, k) for k in (*defaults, "data_dir")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rd", type=int, required=True)
    parser.add_argument("--analysis-mode", "--analysis_mode", required=True, choices=MODES)
    add_options(parser)
    args = parser.parse_args()
    with workflow_lock(PWA_DIR):
        journal = Trajectory(PWA_DIR, resume=True)
        configure(args, journal)
        generate_fix(args.rd, args.analysis_mode, args, journal)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError, yaml.YAMLError) as exc:
        sys.exit(f"generate_fix: {exc}")
