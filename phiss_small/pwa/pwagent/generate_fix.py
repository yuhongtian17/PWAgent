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
from read_fit_product import (DEFAULT_CVG_THR, GROUPS, fit_outcome,
                              plot_paths, read_fit_product, scan_evidence, scan_members, state_edits)
from launch_fit import (PWA_DIR, add_fit_options, completed_review, ordered_review_edits, review_combinations,
                        review_plan_file, run_combine, run_review, run_single)
from generate_fix_prompt import ADVICE, BEST, MODES, PLAN_REVIEW, REASSESS, selection_prompt
from assess_projections import assess_candidates, projection_assessments
from read_source_data import read_source_data
from fit_advice import (cancellation_zones, check_failure_review, failure_causes,
                        fit_sources, independent_deficits, reread_advice, validate_advice)
from termination_prompt import combine_measurements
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
    catalog = read_states(pwa / "config" / "States_phiss_all.yaml")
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
    expected = read_yaml(pwa / "config/config_phiss.yaml").get("plot", {}).get("mass", {})
    for record in records.values():
        record["missing_mass_plots"] = [g for g in expected if not any(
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
                          passed=assessment["passed"] and not uncertain and not any(
                              any(group.values()) for group in required.values()))
    prev["fits"] = {k: concise(f["states"], f) for k, f in records.items()}
    context = {"round": rd, "mode": mode, "baseline_states": prev["selection"]["states"], "catalog": catalog,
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
        required_text(answer, "summary")
        result = {**assessment, "summary": answer["summary"], "next_fit": answer.get("next_fit")}
        if prior_advice:
            answer = {**answer, "evidence_used": context["reread_observations"]}
            tested = [v["states"] for k, v in records.items() if "/job_phiss_review/" in k]
            check_failure_review(answer, prior_advice, prev["selection"]["states"], tested, allow_unchanged=True)
            result.update(evidence_used=answer["evidence_used"], failure_review=answer["failure_review"])
        validate_advice(result, sources, prev["selection"]["states"], catalog, records)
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


def build_review_plan(answer, edits, required_ids, replacement_ids=()):
    required_text(answer, "rationale")
    individual = answer.get("individual_ids", [])
    if not isinstance(individual, list) or not all(isinstance(k, str) and k in edits for k in individual):
        raise ValueError("Choose individual_ids from the exact one-state scan IDs")
    groups = answer.get("joint_groups", [])
    if not isinstance(groups, list):
        raise ValueError("Provide joint_groups as an array; use [] for individual fits only")
    selected = list(dict.fromkeys([*required_ids, *individual]))
    plan = [edits[key] for key in selected]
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
    if any(not any(key in group for group in groups) for key in replacement_ids):
        raise ValueError("Removing the last wave requires a joint group with a replacement addition")
    return {"rationale": answer["rationale"], "individual_ids": selected, "joint_groups": groups, "combos": plan}


def decision_history(journal):
    # Keep every fitted configuration and verdict; raw readings and attachments live in their audits.
    rounds = []
    for row in journal.rounds:
        entry = {k: row[k] for k in ("rd", "mode", "directory") if k in row}
        if "selection" in row:
            entry["selection"] = {k: row["selection"][k] for k in ("states", "rationale", "source")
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
    baseline = read_states(state_file(pwa, rd - 1))
    catalog = read_yaml(pwa / "config" / "States_phiss_all.yaml")
    edits = {k: state_edits(baseline, fit["states"]) for k, fit in previous["fits"].items()
             if fit["operation"] in ("add", "drop")}
    assessment = row["analysis"]
    targets = assessment["uncertain_combos"]
    required_ids = [key for key in targets if any(previous["fits"][key]["states"].values())]
    replacement_ids = [key for key in targets if key not in required_ids]

    def validate(answer):
        answer = {**answer, "evidence_used": context["reread_observations"]}
        plan = build_review_plan(answer, edits, required_ids, replacement_ids)
        models = review_combinations(plan["combos"], baseline, catalog)
        check_failure_review(answer, assessment["next_fit"], baseline, models)
        return {**plan, "evidence_used": answer["evidence_used"], "failure_review": answer["failure_review"]}

    plan_path = review_plan_file(pwa, rd - 1)
    path = audit_file(pwa, plan_path.with_suffix(".audit.json").name)
    context = {"round": rd, "mode": row["mode"], "trajectory": decision_history(journal), "catalog": catalog,
               "baseline_states": baseline, "scan_edits": edits, "required_individual_ids": required_ids,
               "required_replacement_ids": replacement_ids}
    context.update(reread_advice(journal, row, assessment["next_fit"], args))
    answer = ask(args, path, journal.data["run_id"], rd, "plan_review", PLAN_REVIEW, context, [], validate)
    write_json(plan_path, answer["combos"])
    row.update(review_plan=answer,
               review_plan_file=plan_path.relative_to(pwa).as_posix(),
               review_plan_audit=path.relative_to(pwa).as_posix())
    journal.save()
    return answer["combos"]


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

    # A resumed review follows the models actually selected after rereading.
    # The analyst's original suggested edit is never a required scan ID.
    if completed is not None:
        plan_path = review_plan_file(journal.pwa, prior_rd)
        saved_plan = row.get("review_plan")
        if not saved_plan:
            path = audit_file(journal.pwa, plan_path.with_suffix(".audit.json").name)
            saved = audit_answer(path, row["rd"], "plan_review", row["mode"])
            if saved:
                saved_plan = saved[1]
                row["review_plan_audit"] = path.relative_to(journal.pwa).as_posix()
        if not saved_plan or ordered_review_edits(saved_plan["combos"]) != ordered_review_edits(completed):
            # A completed repeat can still overturn an initially passing result.
            saved_plan = {"combos": completed, "rationale": "Recovered the verified review fits."}
        if assessment["passed"] or "failure_review" in saved_plan:
            catalog = read_states(journal.pwa / "config" / "States_phiss_all.yaml")
            models = review_combinations(completed, baseline, catalog)
            required = [previous["fits"][key]["states"] for key in assessment["uncertain_combos"]]
            covered = {state_key(model) for model in models}
            old_waves = {w for names in baseline.values() for w in names}
            replacement = any(old_waves.isdisjoint(w for names in m.values() for w in names) for m in models)
            if all(state_key(m) in covered if any(m.values()) else replacement for m in required):
                try:
                    if not assessment["passed"]:
                        check_failure_review(saved_plan, assessment["next_fit"], baseline, models)
                except ValueError:
                    pass  # Replan using the current evidence.
                else:
                    row.update(review_plan=saved_plan, review_plan_file=plan_path.relative_to(journal.pwa).as_posix())
                    if not plan_path.is_file():
                        write_json(plan_path, completed)
                    return analyze(journal, row, args, review=True)
    if capped:
        return assessment
    plan = plan_review(journal, row, args)
    if completed is None or ordered_review_edits(completed) != ordered_review_edits(plan):
        run_review(journal.pwa, prior_rd, plan, args)
    return analyze(journal, row, args, review=True)


def choose(journal, row, args, target, ranking):
    rd, mode, pwa = row["rd"], row["mode"], journal.pwa
    catalog = read_yaml(pwa / "config" / "States_phiss_all.yaml")
    context = {"round": rd, "mode": mode, "trajectory": decision_history(journal)}
    assessment = row.get("review", row.get("analysis", {}))
    advice = assessment.get("next_fit")
    if advice:
        context.update(reread_advice(journal, row, advice, args))
    if ranking:
        eligible = journal.eligible(mode)
        if not eligible:
            reason = "assessed successful fit" if mode == "single_judge" else "historical fit passing the single-fit check"
            raise ValueError(f"No {reason} in {mode}; inspect the saved assessment and next_fit recommendations")
        context["eligible_sources"] = list(eligible)

        def validate(answer):
            required_text(answer, "rationale")
            if not isinstance(answer.get("source"), str) or answer["source"] not in eligible:
                raise ValueError("Select an exact eligible source from this stage")
            if advice:
                answer = {**answer, "evidence_used": context["reread_observations"]}
                check_failure_review(answer, advice, journal.rounds[rd - 1]["selection"]["states"],
                                     [eligible[answer["source"]]["states"]], allow_unchanged=True)
            return answer

        prompt = BEST
    else:
        context["catalog"] = catalog
        if mode == "single_init":
            context.pop("trajectory")
            context["source_data"] = read_source_data(args.data_dir, pwa / "config" / "config_phiss.yaml")
        if mode == "combine_judge":
            context["previous_states"] = journal.rounds[rd - 1]["selection"]["states"]
            context["required_edits"] = assessment["required_edits"]
        properties = pwa / "config" / "Resonances.yaml"
        if properties.is_file():
            res = read_yaml(properties)
            fields = ("J", "P", "mass", "m0", "width", "g0")
            context["resonances_GeV"] = {n: {k: res[n][k] for k in fields if k in res[n]}
                                         for names in catalog.values() for n in names if n in res}

        def validate(answer):
            states = check_selection(answer, mode, catalog, journal, context.get("required_edits"))
            if advice:
                answer = {**answer, "evidence_used": context["reread_observations"]}
                before = journal.rounds[rd - 1]["selection"]["states"]
                check_failure_review(answer, advice, before, [states])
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
