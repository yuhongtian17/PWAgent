#!/usr/bin/env python3
"""Perform one analysis round and its requested fit or final selection."""

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from warnings import warn

import yaml

from analyze_api import (DEFAULT_API_KEY, add_api_options, archive_audit, ask, atomic_output,
                          audit_answer, audit_file, read_yaml, write_json)
from read_fit_product import (DEFAULT_CVG_THR, GROUPS, fit_outcome,
                              plot_paths, read_fit_product, scan_evidence, scan_members)
from launch_fit import PWA_DIR, add_fit_options, completed_review, run_combine, run_review, run_single
from generate_fix_prompt import ADVICE, BEST, MODES, PLAN_REVIEW, REASSESS, selection_prompt
from assess_projections import assess_candidates, projection_assessments
from read_source_data import read_source_data
from reply_fields import description
from fit_advice import (cancellation_zones, check_failure_review, failure_causes,
                        fit_sources, independent_deficits, reread_advice, validate_advice)
from state_catalog import (apply_edits, difference, expand, initialize_catalog, model_ids,
                           read_catalog, sync_catalog, valid_edits)
from termination_prompt import combine_measurements
from trajectory import Trajectory, complete_scan, read_states, state_file, state_key, workflow_lock


def check_selection(answer, mode, context, journal):
    candidates = context["catalog"]["candidates"]
    choice = apply_edits(answer.get("edits"), context["previous_model"], candidates)
    states = expand(candidates, choice["model"])
    if mode == "single_init":
        for group, names in expand(candidates).items():
            if not len(names) // 2 <= len(states[group]) <= (len(names) + 1) // 2:
                warn(f"{group}: initial selection differs from the requested half", stacklevel=2)
    if mode == "single_judge" and state_key(states) in journal.seen():
        warn("The selected configuration has been fitted before", stacklevel=2)
    if mode == "combine_judge":
        missing = set(context["required_edits"]) - set(choice["edits"])
        if missing:
            warn(f"Selected model omits recommended scan edits {sorted(missing)}", stacklevel=2)
        if state_key(states) in {state_key(s) for s in journal.data["scanned_baselines"]}:
            warn("The selected model has been used as a scan baseline", stacklevel=2)
    return {**choice, "states": states, "rationale": description(answer, "rationale")}


def concise(states, fit):
    stats = fit["random_starts"]
    record = {k: fit[k] for k in ("success", "outcome", "nll", "free_parameters", "aic")}
    record.update(states=states, failed=stats["failed"], expected=stats["expected"], reported=stats["reported"],
                  starts_at_best_nll=stats["starts_at_best_nll"])
    if fit["covariance"]:
        record["covariance"] = fit["covariance"]
    if fit["fractions"]:
        record["cancellation_flags"] = fit["fractions"]["cancellation_flags"]
        record["diagonal_sum"] = fit["fractions"]["diagonal_sum"]
        record["largest_cancellations"] = fit["fractions"]["largest_cancellations"][:2]
    for k in ("operation", "target", "comparison", "baseline_id", "dalitz_check", "single_pass",
              "projection_statuses", "projection_summary"):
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
    ledger = read_catalog(pwa)
    names = ledger["candidates"]
    catalog = expand(names)
    history = {}
    candidates, gains = {}, {}
    if scan:
        records = scan_evidence(directory, args.cvg_thr, include_review=review)
        if not complete_scan(records, prev["selection"]["states"], catalog):
            raise ValueError(f"Incomplete one-state add/drop scan in {directory}")
        baselines = [v for v in records.values() if v["operation"] == "baseline"]
        if len(baselines) != (3 if review else 2) or any(state_key(f["states"]) != state_key(prev["selection"]["states"])
                                                         for f in baselines):
            raise ValueError(f"Missing or mismatched scan baselines in {directory}")
        candidates = scan_candidates(records, prev["selection"]["states"])
        gains = {op: sorted(-f["comparison"]["delta_aic_variant_minus_baseline"] for f in records.values()
                            if f["operation"] == op and f["comparison"]) for op in ("add", "drop")}
    else:
        fit = read_fit_product(directory, cvg_thr=args.cvg_thr)
        fit.update(id=directory.name, states=prev["selection"]["states"], plots=[p.name for p in plot_paths(directory)])
        records = {directory.name: fit}
        baselines = [fit]
        for prior in journal.rounds[:rd - 1]:
            key = prior.get("directory", "")
            if key.startswith("output_"):
                history[key] = prior["fits"][key]
    sources = fit_sources(pwa, directory.name, records)
    default_plots = read_yaml(pwa / "config/config_phiss.yaml").get("plot", {})
    for record in records.values():
        snapshot = pwa / record["id"] / "config_phiss.yaml"
        plots = read_yaml(snapshot).get("plot", {}) if snapshot.is_file() else default_plots
        dalitz = plots.get("2Dplot", {}).get("dalitz", {})
        record["configured_dalitz_axes"] = {k: dalitz[k] for k in ("x", "y") if k in dalitz}
        record["missing_mass_plots"] = [g for g in plots.get("mass", {}) if not any(
            Path(plot).stem.endswith("m_" + g) for plot in record["plots"])]
    step = "review" if review else "analysis"
    reports = projection_assessments(journal, row, args, records, history)
    assessment = combine_measurements({b["id"]: reports[b["id"]] for b in baselines})
    properties = read_yaml(pwa / "config/Resonances.yaml")
    assessment["cancellation_zones"] = cancellation_zones(assessment["interference_regions"], catalog, properties)
    assessment["independent_deficits"] = independent_deficits(assessment["projection_checks"],
                                                              assessment["cancellation_zones"], catalog, properties)
    if scan:
        decisions, uncertain, required = assess_candidates(journal, row, args, candidates, records, reports, gains)
        assessment.update(candidates=decisions, uncertain_combos=uncertain, required_edits=required,
                          passed=assessment["passed"] and not uncertain and not required)
    prev["fits"] = {k: concise(f["states"], f) for k, f in records.items()}
    context = {"round": rd, "mode": mode, "baseline_states": prev["selection"]["states"], "catalog": ledger,
               "previous_model": ledger["rounds"][str(rd - 1)]["model"],
               "available_files": list(sources), "cvg_thr": args.cvg_thr, "baseline_results": assessment,
               "failure_causes": sorted(failure_causes(assessment)), "one_state_aic_gains": gains}
    if scan:
        context["matched_variants"] = {k: {"statistics": f["comparison"], "states": f["states"],
                                            "dalitz_check": reports[k]["dalitz_check"]}
                                       for k, f in records.items() if f["operation"] != "baseline"}
    prior_advice = row["analysis"].get("next_fit") if review else None
    if review:
        context["review_plan"] = row["review_plan"]
    if prior_advice:
        context.update(reread_advice(journal, row, prior_advice, args))

    def validate(answer):
        result = {**assessment, "summary": description(answer, "summary"), "next_fit": answer.get("next_fit")}
        if prior_advice:
            tested = [item["edits"] for item in row["review_plan"]["combos"]]
            reviews = check_failure_review(answer, prior_advice, context["reread_observations"], tested, names)
            result.update(evidence_used=context["reread_observations"], failure_review=reviews)
        validate_advice(result, sources, prev["selection"]["states"], names, records)
        return result

    suffix = "review.json" if review else "audit.json"
    path = audit_file(pwa, f"{directory.name}.{suffix}")
    prompt = ADVICE + ("\n" + REASSESS if review else "")
    row[step] = ask(args, path, journal.data["run_id"], rd, step, prompt, context, [], validate)
    row["reviewed"] = directory.name
    row["analysis_cvg_thr"] = args.cvg_thr
    row[step + "_audit"] = path.relative_to(pwa).as_posix()
    journal.save()
    return row[step]


def build_review_plan(answer, previous, names, required, replacements):
    """Preserve every mandatory single regardless of omissions in the proposed tests."""
    combos = [{"edits": [], "model": previous}]
    seen = {tuple(previous)}
    tests = answer.get("tests")
    if not isinstance(tests, list):
        warn("Missing review tests. Using the mandatory controls.", stacklevel=2)
        tests = []
    for changes in [[i] for i in required] + tests:
        try:
            combo = apply_edits(changes, previous, names)
        except ValueError as exc:
            warn(f"Skipping unusable review test: {exc}", stacklevel=2)
            continue
        key = tuple(combo["model"])
        if key in seen:
            warn(f"Skipping repeated review model {combo['model']}", stacklevel=2)
            continue
        seen.add(key)
        combos.append(combo)
    for i in replacements:
        if not any(i in c["edits"] and any(j > 0 for j in c["edits"]) for c in combos):
            raise ValueError(f"Removing the last wave ({i}) requires a joint test with an addition")
    return {"rationale": description(answer, "rationale"), "combos": combos}


def decision_history(journal):
    # Keep every fitted configuration and verdict; raw readings and attachments live in their audits.
    rounds = []
    for row in journal.rounds:
        entry = {k: row[k] for k in ("rd", "mode", "directory") if k in row}
        if "selection" in row:
            entry["selection"] = {k: row["selection"][k] for k in ("model", "edits", "rationale", "source", "failure_review", "warnings")
                                  if k in row["selection"]}
        if "fits" in row:
            entry["fits"] = {k: {f: v[f] for f in ("states", "nll", "aic", "free_parameters", "outcome",
                                                    "failed", "expected", "single_pass", "projection_statuses",
                                                    "projection_summary") if f in v} for k, v in row["fits"].items()}
        assessment = row.get("review", row.get("analysis", {}))
        if assessment:
            entry["assessment"] = {k: assessment[k] for k in ("summary", "passed", "diagnostics", "required_edits")
                                   if k in assessment}
            if assessment.get("candidates"):
                entry["assessment"]["effects"] = {k: {field: v[field] for field in ("operation", "effect", "evidence")
                                                     if field in v} for k, v in assessment["candidates"].items()}
        rounds.append(entry)
    return {"rounds": rounds, "scanned_baselines": journal.data["scanned_baselines"],
            "previously_fitted": journal.data.get("previously_fitted", [])}


def plan_review(journal, row, args):
    rd, pwa = row["rd"], journal.pwa
    previous = journal.rounds[rd - 1]
    ledger = read_catalog(pwa)
    names = ledger["candidates"]
    baseline = ledger["rounds"][str(rd - 1)]["model"]
    assessment = row["analysis"]
    required, replacements = [], []
    for key in assessment["uncertain_combos"]:
        model = model_ids(names, previous["fits"][key]["states"])
        changes = difference(baseline, model)
        if len(changes) != 1:
            raise ValueError(f"Expected a single-wave control: {key}")
        (required if model else replacements).append(changes[0])
    context = {"round": rd, "mode": row["mode"], "trajectory": decision_history(journal), "catalog": ledger,
               "previous_model": baseline, "required_individual": required, "required_replacement": replacements}
    advice = assessment["next_fit"]
    context.update(reread_advice(journal, row, advice, args))

    def validate(answer):
        plan = build_review_plan(answer, baseline, names, required, replacements)
        applied = [item["edits"] for item in plan["combos"]]
        reviews = check_failure_review(answer, advice, context["reread_observations"], applied, names)
        return {**plan, "evidence_used": context["reread_observations"], "failure_review": reviews}

    path = audit_file(pwa, f"jobs_{rd - 1}.plan.audit.json")
    answer = ask(args, path, journal.data["run_id"], rd, "plan_review", PLAN_REVIEW, context, [], validate)
    row.update(review_plan=answer, review_plan_audit=path.relative_to(pwa).as_posix())
    journal.save()
    sync_catalog(journal)


def current_assessment(assessment):
    return ("projection_checks" in assessment and
            (assessment.get("passed") or bool(assessment.get("next_fit", {}).get("issues"))))


def assess_scan(journal, row, args, capped):
    prior_rd = row["rd"] - 1
    resume = getattr(args, "auto_resume", False) or getattr(args, "resume", None) is not None
    completed = completed_review(journal.pwa, prior_rd, row) if resume else None
    previous = journal.rounds[prior_rd]
    baseline = previous["selection"]["states"]
    assessment = row.get("analysis") if completed is not None else None
    if completed is not None and assessment is None:
        path = audit_file(journal.pwa, f"jobs_{prior_rd}.audit.json")
        saved = audit_answer(path, row["rd"], "analysis", row["mode"])
        if (saved and current_assessment(saved[1]) and saved[0]["cvg_thr"] == args.cvg_thr
                and state_key(saved[0]["baseline_states"]) == state_key(baseline)):
            assessment = saved[1]
            row.update(analysis=assessment, analysis_cvg_thr=args.cvg_thr,
                       analysis_audit=path.relative_to(journal.pwa).as_posix())
    if not assessment or not current_assessment(assessment):
        assessment = analyze(journal, row, args)
    row.pop("review", None)
    row.pop("review_audit", None)
    if completed is None and (capped or assessment["passed"] or
                               (assessment["baseline_single_passed"] and not assessment["uncertain_combos"])):
        return assessment

    if completed is not None:
        saved_plan = row.get("review_plan")
        if not saved_plan:
            path = audit_file(journal.pwa, f"jobs_{prior_rd}.plan.audit.json")
            saved = audit_answer(path, row["rd"], "plan_review", row["mode"])
            if saved and saved[1]["combos"] == completed:
                saved_plan = saved[1]
                row["review_plan_audit"] = path.relative_to(journal.pwa).as_posix()
        row["review_plan"] = saved_plan or {"combos": completed, "rationale": "Verified completed review fits."}
        return analyze(journal, row, args, review=True)
    plan_review(journal, row, args)
    run_review(journal.pwa, prior_rd, args)
    return analyze(journal, row, args, review=True)


def choose(journal, row, args, target, ranking):
    rd, mode, pwa = row["rd"], row["mode"], journal.pwa
    ledger = read_catalog(pwa)
    names = ledger["candidates"]
    previous = ledger["rounds"][str(rd - 1)]["model"] if rd else []
    context = {"round": rd, "mode": mode, "catalog": ledger, "previous_model": previous}
    if mode == "single_init":
        context["source_data"] = read_source_data(args.data_dir, pwa / "config" / "config_phiss.yaml")
    else:
        context["trajectory"] = decision_history(journal)
    assessment = row.get("review", row.get("analysis", {}))
    advice = assessment.get("next_fit")
    if advice:
        context.update(reread_advice(journal, row, advice, args))
    if ranking:
        eligible = journal.eligible(mode)
        if not eligible:
            raise ValueError(f"No eligible historical fit for {mode}. Inspect the saved assessment.")
        context["eligible_sources"] = {key: model_ids(names, fit["states"]) for key, fit in eligible.items()}
    elif mode == "combine_judge":
        context["required_edits"] = assessment["required_edits"]
    properties = pwa / "config" / "Resonances.yaml"
    if properties.is_file():
        res = read_yaml(properties)
        fields = ("J", "P", "mass", "m0", "width", "g0")
        context["resonances_GeV"] = {n: {k: res[n][k] for k in fields if k in res[n]}
                                     for group in expand(names).values() for n in group if n in res}

    def validate(answer):
        if ranking:
            source = answer.get("source")
            if not isinstance(source, str) or source not in eligible:
                raise ValueError("Select an exact eligible source from this stage")
            model = context["eligible_sources"][source]
            edits = difference(previous, model)
            requested = answer.get("edits")
            if not isinstance(requested, list) or set(valid_edits(requested, previous, names)) != set(edits):
                warn("Ranking edits differ from the verified historical source. Using its actual difference.", stacklevel=2)
            result = {"source": source, "model": model, "edits": edits, "states": expand(names, model),
                      "rationale": description(answer, "rationale")}
        else:
            result = check_selection(answer, mode, context, journal)
        if advice:
            observations = context["reread_observations"]
            result["failure_review"] = check_failure_review(answer, advice, observations, [result["edits"]], names)
            result["evidence_used"] = observations
        return result

    audit = audit_file(pwa, target.with_suffix(".audit.json").name)
    step = "rank" if ranking else "select"
    prompt = BEST if ranking else selection_prompt(mode)
    answer = ask(args, audit, journal.data["run_id"], rd, step, prompt, context, [], validate)
    return {**answer, "method": step, "audit": audit.relative_to(pwa).as_posix()}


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


def record_selection(journal, row, args, target):
    """Commit the complete decision before emitting a fit input."""
    selection = row["selection"]
    path = audit_file(journal.pwa, target.with_suffix(".audit.json").name)
    if selection["method"] in ("select", "rank"):
        audit = json.loads(path.read_text(encoding="utf-8"))
    else:
        archive_audit(path)
        audit = {"run_id": journal.data["run_id"], "round": row["rd"], "step": selection["method"],
                 "status": "accepted", "attempts": []}
    selection["audit"] = path.relative_to(journal.pwa).as_posix()
    ledger = read_catalog(journal.pwa)
    previous = ledger["rounds"][str(row["rd"] - 1)]["model"] if row["rd"] else []
    if "model" not in selection:
        model = model_ids(ledger["candidates"], selection["states"])
        if not model:
            raise ValueError("Cannot initialize an empty amplitude")
        selection.update(model=model, edits=difference(previous, model), states=expand(ledger["candidates"], model))
    assessment = row.get("review", row.get("analysis", {}))
    if assessment.get("next_fit"):
        selection["focus"] = assessment["next_fit"]["issues"]
    # A resumed run can reuse an earlier assessment and plan without making new requests.
    recorded_steps = {message["step"] for message in args.round_dialogues}
    for step, key in (("analysis", "analysis_audit"), ("plan_review", "review_plan_audit")):
        if key in row and step not in recorded_steps:
            saved = journal.pwa / row[key]
            if saved.is_file():
                args.round_dialogues.append(json.loads(saved.read_text(encoding="utf-8")))
    audit.update(effective_answer=selection, related_dialogues=args.round_dialogues)
    write_json(path, audit)
    journal.save()


def write_selection(journal, row):
    ledger = sync_catalog(journal)
    entry = ledger["best"] if row["final"] else ledger["rounds"][str(row["rd"])]
    states = expand(ledger["candidates"], entry["model"])
    target = journal.pwa / row["states_file"]
    if target.is_file():
        if state_key(read_states(target)) != state_key(states):
            raise ValueError(f"The configuration differs from its recorded selection: {target}")
        return
    with atomic_output(target) as stream:
        yaml.safe_dump(states, stream, allow_unicode=True, sort_keys=False)


def generate_fix(rd, analysis_mode, args, journal):
    """Analyze, select and fit one round. Return the next phase or 'done'."""
    mode, pwa = analysis_mode, journal.pwa
    row = journal.begin(rd, mode)
    if "next_mode" in row:
        return row["next_mode"]
    numbered = state_file(pwa, rd)
    best = pwa / "config" / "States_phiss_fix_best.yaml"
    if "selection" not in row:
        args.round_dialogues = []
        seed = pwa / "config" / "States_phiss_fix_init.yaml"
        use_seed = mode == "single_init" and seed.is_file()
        # A failed request must not expose an old YAML as this round's decision.
        if not use_seed and not has_api_key(args):
            raise ValueError("Supply your provider key with --api-key or PWA_API_KEY")
        numbered.unlink(missing_ok=True)
        if mode == "combine_judge":
            best.unlink(missing_ok=True)
        if "analysis" in row and (row["analysis_cvg_thr"] != args.cvg_thr or not current_assessment(row["analysis"])):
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
        row.update(selection=selection, states_file=target.relative_to(pwa).as_posix(), advance=advance, final=final)
        record_selection(journal, row, args, target)

    write_selection(journal, row)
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
    resume = getattr(args, "auto_resume", False) or getattr(args, "resume", None) is not None or hasattr(args, "rd")
    initialize_catalog(journal, resume)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rd", type=int, required=True)
    parser.add_argument("--analysis-mode", "--analysis_mode", required=True, choices=MODES)
    add_options(parser)
    args = parser.parse_args()
    with workflow_lock(PWA_DIR):
        journal = Trajectory(PWA_DIR, resume=True)
        configure(args, journal)
        sync_catalog(journal)
        generate_fix(args.rd, args.analysis_mode, args, journal)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError, yaml.YAMLError) as exc:
        sys.exit(f"generate_fix: {exc}")
