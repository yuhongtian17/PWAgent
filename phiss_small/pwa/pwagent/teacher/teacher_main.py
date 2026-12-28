"""Assess fits with matched evidence, then resolve the next workflow action."""
from functools import partial

from pwagent.system.history import (
    History, brief, delta, model_id, priority, stability_risk, stage_of, usable, used,
)
from pwagent.system.decisions import decide
from pwagent.system.queueing import awaiting_baseline
from pwagent.system.significance import compare as significance, log_result, report
from pwagent.system.json_writer import write_json
from pwagent.system.utils import ask, audit_file, difference
from pwagent.teacher.teacher_api_validator import (
    DIAGNOSTICS, advice, history_screen, ranking, scan_decision, suggestions, validate_fit,
)
from pwagent.teacher.teacher_prompt import FIT, HISTORY, RANK, SCAN, SCAN_GUIDE, SINGLE, POST
from pwagent.teacher.teacher_utils import (
    evidence_index, fit_records, fit_summary, original_plot, plot_paths, read_fit_product,
)


def read_results(pwa, row, names, args, history):
    directory = pwa / row["directory"]
    backend = row["backend"]
    if row["kind"] == "scan":
        fits = fit_records(directory, names, row["models"][0]["model"], args.uncvg_thr)
        for op in ("add", "drop"):
            job = directory/f"job_phiss_{op}"
            for ident, result in report(job, backend, args.tf_pwa_root).items():
                fits[f"{directory.name}/{job.name}/{ident}"]["significance"] = result
        return fits
    fits = {}
    for item in row["models"]:
        folder = pwa/item["id"]
        fit = {"operation": "single", "model": item["model"],
               **read_fit_product(folder, args.uncvg_thr)}
        fits[item["id"]] = fit
        base = history.fits.get(item.get("base"))
        if not base:
            continue
        edits = difference(base["model"], item["model"])
        if len(edits) != 1:
            continue
        # Never mix likelihoods from two different backends.
        matches = [i for i in history.by_model[model_id(base["model"])] if
                   history.fits[i]["backend"] == backend and usable(history.fits[i])]
        op = "add" if edits[0] > 0 else "drop"
        if not matches:
            fit["significance"] = {"sigma": None, "reason": "no_matched_backend", "operation": op}
            continue
        source = item["base"] if item["base"] in matches else matches[-1]
        result = significance(history.fits[source], fit, op, backend, args.tf_pwa_root)
        result.update(base=source, edit=edits[0])
        fit["significance"] = result
        log_result(folder, names[abs(edits[0])-1], result)
    return fits


def matched_source(row, ident, record, history):
    if row["backend"] != "tf_pwa":
        return None
    source = row["selection"]["source"]
    if row["kind"] == "scan":
        source += "/" + ident.split("/", 1)[1]
    fast = history.fits.get(source)
    if (not fast or fast["backend"] != "fast" or fast["model"] != record["model"]
            or fast["operation"] != record["operation"] or fast.get("edit") != record.get("edit")
            or (row["kind"] == "single" and fast["single_check"] != "pass")):
        raise ValueError(f"Missing or mismatched fast counterpart of {ident}: {source}")
    return source


def images_for(pwa, ident):
    return [part for plot in plot_paths(pwa / ident)
            for part in original_plot(plot, plot.relative_to(pwa).as_posix())]


def review_entry(fit):
    return {**brief(fit), **{k: fit[k] for k in ("summary", "evidence")
                             if k in fit}}


def compare(fit, other):
    return {**brief(other), "edit_from_current": difference(fit["model"], other["model"]),
            "other_minus_current": delta(other, fit)}


def assess(pwa, args, path, dialogue, context, ident, record, comparisons,
           previous=None, source=None):
    if not record["model"]:
        # Dropping the only logical wave leaves zero intensity. There is no trial
        # distribution, numerical failure or plot to diagnose.
        if record["operation"] != "drop":
            raise ValueError("Empty amplitude outside a singleton deletion")
        return {"single_check": "fail", "broad_agreement": False,
                "diagnostics": dict.fromkeys(DIAGNOSTICS, "not_applicable"),
                "evidence": {}, "changes": {},
                "summary": "Empty deletion leaves zero intensity, so there is no fit to assess."}
    images = images_for(pwa, ident)
    data = {**context, "fit_id": ident, "model_id": model_id(record["model"]), "fit": record, "comparisons": comparisons}
    if previous:
        data["previous_assessment"] = review_entry(previous)
    if source:
        other = read_fit_product(pwa / source, args.uncvg_thr)
        data["fast_counterpart"] = {"fit_id": source, "product": other,
                                    "original_minus_fast": delta(record, other)}
        images += images_for(pwa, source)
    step = "reassess" if "reassessing" in context else "read_fit"
    return ask(args, path, dialogue, step, FIT, data, images,
               partial(validate_fit, fit=record, uncvg_thr=args.uncvg_thr, previous=previous,
                       names=context["candidates"]))


def requested_reviews(selection):
    pending = {}
    for request in selection.get("reopen", []):
        pending[request["source"]] = ([request["compare"]], request["reason"])
    for review in selection.get("reviews", {}).values():
        if review["decision"] == "support":
            continue
        for i in review["fit_ids"]:
            pending.setdefault(i, ([j for j in review["fit_ids"] if i != j], review["reason"]))

    return pending


def screen_history(args, path, dialogue, context, history, fits, selection):
    """Show every historical attempt to Teacher, without replaying images or chats."""
    requests = requested_reviews(selection)
    fields = ("model_id", "model", "backend", "outcome", "aic", "nll", "free_parameters", "convergence",
              "net_interference", "broad_agreement", "diagnostics", "single_check",
              "summary", "evidence", "paired_with", "fixed_convergence", "revised_at", "significance", "effect")
    def digest(f):
        return {field: f[field] for field in fields if field in f}

    fresh = {i: digest(f) for i, f in fits.items()}
    pages = []
    # Page size limits only the context of each independent request.
    ids = [i for i, f in history.fits.items() if context["analysis_stage"] == "single_judge"
           or f["operation"] == "baseline" or i in requests]
    for start in range(0, len(ids), 48):
        entries, controls = {}, {}
        for ident in ids[start:start+48]:
            old = history.fits[ident]
            entries[ident] = {
                **digest(old),
                "previous_controls": sorted({j for rev in old["revisions"] for j in rev["compared_with"]}),
            }
            if ident in requests:
                comparisons, reason = requests[ident]
                entries[ident]["student_request"] = {"comparisons": comparisons, "reason": reason}
                controls.update({j: digest(history.fits[j]) for j in comparisons})
        page = ask(args, path, dialogue, "screen_history", HISTORY,
                   {**context, "new_fits": fresh, "historical_fits": entries,
                    "requested_controls": controls}, [],
                   partial(history_screen, historical=entries, controls=set(fresh) | set(controls)))
        pages.append(page)
    return pages


def review_queue(history, fits, selection):
    """Targeted cross-stage checks during combine_judge."""
    pending = requested_reviews(selection)

    def evidence_id(f):
        return (model_id(f["model"]), f["backend"])

    records = {**history.fits, **fits}
    candidates = []
    for ident, old in history.fits.items():
        if not usable(old):
            continue
        explicit, reason = pending.get(ident, ([], "New matched comparison"))
        seen = {evidence_id(records[j]) for i in history.by_model[model_id(old["model"])]
                if records[i]["backend"] == old["backend"]
                for rev in records[i]["revisions"] for j in rev["compared_with"]}
        links = {}
        for j in [*explicit, *fits]:
            new = records[j]
            if not usable(new) or evidence_id(new) in seen:
                continue
            edit = difference(old["model"], new["model"])
            if j not in explicit:
                if (len(edit) > 1 or new.get("paired_with") == ident
                        or old["diagnostics"]["nonconvergence"] == "present"
                        and old.get("convergence", {}).get("failed_fraction") is not None
                        and old.get("fixed_convergence")):
                    continue
                # Do not spend a visual review on a duplicate diagnosis or a
                # changed numerical convergence flag alone. An explicit challenge
                # can still reopen a shared interpretation.
                same = (new["broad_agreement"] == old["broad_agreement"] and
                        all(new["diagnostics"][d] == old["diagnostics"][d]
                            for d in DIAGNOSTICS if d != "nonconvergence"))
                if same and (old["single_check"] != "uncertain" or not edit):
                    continue
            links.setdefault(evidence_id(new), j)
        if links:
            score = (not bool(explicit), len(old["revisions"]),
                     old["single_check"] == "pass", priority(old)[:-1],
                     not stability_risk(old), priority(old)[-1], ident)
            candidates.append((score, ident, list(links.values()), reason))
    chosen = {}
    for _, ident, links, reason in sorted(candidates):
        chosen.setdefault(model_id(records[ident]["model"]), (ident, links, reason))
        if len(chosen) == 3:
            break
    return list(chosen.values())


def reassess(pwa, args, path, dialogue, context, history, fits, queue):
    changes = {}
    records = {**history.fits, **fits}
    for ident, comparisons, reason in queue:
        old = records[ident]
        links = {j: {**compare(old, records[j]), "summary": records[j]["summary"]}
                 for j in comparisons}
        product = read_fit_product(pwa / ident, args.uncvg_thr)
        if not product["success"] or product["nll"] != old["nll"]:
            raise ValueError(f"Cannot reopen missing or altered fit {ident}")
        record = {**product, "model": old["model"], "operation": old["operation"],
                  "significance": old.get("significance")}
        extra = {**context, "backend": old["backend"], "reassessing": ident,
                 "review_trigger": reason, "original_stage": old["stage"]}
        result = assess(pwa, args, path, dialogue, extra, ident, record, links, old,
                        old.get("paired_with"))
        changes[ident] = {**result, "compared_with": comparisons, "trigger": reason}
    return changes


def global_rank(eligible, ask_rank):
    """One compact ballot. Repeated fits of the same wave set share a place."""
    reps = {}
    for ident, fit in eligible.items():
        model = model_id(fit["model"])
        if model not in reps or ("single_check" in fit and priority(fit) < priority(eligible[reps[model]])):
            reps[model] = ident
    ballot = {i: eligible[i] for i in reps.values()}
    def passes(f):
        if "baselines" in f:
            return all(b["check"] == "pass" for b in f["baselines"].values())
        return f.get("single_check") == "pass"
    qualified = {i:f for i,f in ballot.items() if passes(f)}
    return ask_rank(qualified or ballot)


def review(pwa, names, rounds, args):
    row = rounds[-1]
    stage = stage_of(row)
    scan = row["kind"] == "scan"
    history = History(rounds[:-1])
    records = read_results(pwa, row, names, args, history)
    path = audit_file(pwa, row["directory"] + ".audit.json")
    dialogue, fits, paired_effects = [], {}, {}
    post = stage == "combine_judge" and awaiting_baseline(rounds)
    context = {"rd": row["rd"], "analysis_stage": stage, "backend": row["backend"],
               "candidates": names, "next_action": "choose_baseline" if post else "propose",
               "candidate_ids": {str(i): n for i, n in enumerate(names, 1)}}
    limit = getattr(args, stage + "_max_rd")
    spent = used(rounds, stage)
    context["budget"] = {"proposal_batches_used": spent, "proposal_limit": limit,
                         "proposal_batches_left": max(0, limit - spent)}
    summaries = {k: {**fit_summary(f), "model_id": model_id(f["model"]), "fit_id": k}
                 for k, f in records.items()}
    for summary in summaries.values():
        if not summary["model"]:
            summary.update(outcome="empty_amplitude", convergence={})
    for ident, record in records.items():
        source = matched_source(row, ident, record, history)
        # Blind first read. Show numeric controls, never historical labels or proposals.
        peers = {}
        if record["model"]:
            related = history.related(record["model"])
            controls = {k: history.fits[k] for k in related}
            controls.update({k: f for k, f in summaries.items()
                             if k != ident and len(difference(record["model"], f["model"])) <= 1})
            fields = ("model_id", "model", "backend", "nll", "aic", "free_parameters",
                      "convergence", "net_interference", "largest_cancellation", "significance")
            peers = {k: {field: f[field] for field in fields if field in f}
                     for k, f in controls.items()}
        assessment = assess(pwa, args, path, dialogue, context, ident, record,
                            peers, history.fits.get(source), source)
        fits[ident] = {**summaries[ident], **assessment, "backend": row["backend"],
                       "fixed_convergence": args.uncvg_thr > 0}
        if source:
            fits[ident].update(paired_with=source, original_minus_fast=delta(record, history.fits[source]))
            if scan and record["operation"] != "baseline":
                paired_effects[ident] = history.fits[source]["effect"]

    pages = screen_history(args, path, dialogue, context, history, fits, row["selection"])
    queue = [(i, item["compared_with"], item["reason"])
             for page in pages for i, item in page["reopen"].items()]
    if stage == "combine_judge":
        screened = {i for page in pages for i in [*page["keep"], *page["reopen"]]}
        queue.extend(item for item in review_queue(history, fits, row["selection"])
                     if item[0] not in screened)
    revisions = reassess(pwa, args, path, dialogue, context, history, fits, queue)
    guide = {"rd": row["rd"], "analysis_stage": stage, "fits": fits,
             "history_screen": pages, "reassessments": revisions, "signal": "retry", "challenging_edits": []}
    guide["budget"] = context["budget"]
    guide["candidate_ids"] = context["candidate_ids"]
    if scan:
        # Collect independent visual evidence first. The System's sigma decision
        # must already be available when Teacher writes a summary and advice.
        guide.update(ask(args, path, dialogue, "scan_evidence", SCAN,
                         {**context, "fits": fits, "paired_effects": paired_effects,
                          "variant_ids": [i for i,f in fits.items() if f["operation"] != "baseline"]},
                         [], partial(scan_decision, fits=fits, args=args, paired=paired_effects)))
        guide["summary"] = ""
    current = History([*rounds[:-1], {**row, "teacher": guide}])
    guide["topics"] = current.topics()
    focus = set(revisions)
    for f in fits.values():
        if f["operation"] in ("baseline", "single"):
            focus.update(history.related(f["model"]))
    focus.update(i for t in guide["topics"].values() for i in t["examples"])
    memory = current.context(focus - fits.keys())
    sources, profiles = evidence_index(pwa, current.fits)

    prior_effects = {i: {**brief(f), "summary": f["summary"]} for i,f in history.fits.items()
                     if "effect" in f and f["effect"]["effect"] == "uncertain"
                     and f["effect"].get("clear_improvement")
                     and f["effect"]["sigma"] is not None
                     and (f["operation"] == "drop") == (f["effect"]["sigma"] > f["effect"]["threshold"])}

    supplied = {**context, "history": memory, "fits": fits, "reassessments": revisions,
                "model_index": current.catalog(), "prior_visual_conflicts": prior_effects,
                "history_findings": [page["summary"] for page in pages],
                "topics": guide["topics"], "file_catalog": profiles}
    if post:
        supplied["eligible_model_ids"] = list(current.unscanned())
        supplied["previous"] = current.pending_baselines
    if scan:
        supplied["system_verdict"] = {k:guide[k] for k in ("effects","scan_counts","blockers")}
    guide.update(ask(args, path, dialogue, "guide", POST if post else SCAN_GUIDE if scan else SINGLE,
                     supplied, [], partial(advice, sources=sources, history=current, names=names,
                                           post=post, prior_effects=prior_effects, fits=fits)))
    if scan and not post:
        # Always expose actionable blockers. The Student may challenge the interpretation.
        for ident, effect in guide["effects"].items():
            if effect["preference"] not in ("remove","add"):
                continue
            target = fits[ident]["model"]
            if not target or any(s["model"] == target for s in guide["suggestions"]):
                continue
            base = ident.rsplit("/", 1)[0] + "/combo_0000"
            log = ident + "/fit.log"
            extra = {"base": base, "action": "compare", "edit": [effect["edit"]],
                     "reason": f"System: {effect['effect']}, sigma={effect['sigma']}, "
                               f"prefer {effect['preference']} in this context. {effect['reason']}",
                     "files": [log] if log in sources else []}
            guide["suggestions"].extend(suggestions({"suggestions":[extra]}, sources, current, names))

    def rank(eligible, purpose):
        def ask_rank(ballot):
            def summary(f):
                if "operation" not in f:
                    return f
                if len(ballot) <= 32:
                    return review_entry(f)
                return {k:f[k] for k in ("model_id","model","single_check","diagnostics","aic","nll",
                         "free_parameters","convergence","net_interference","significance") if k in f}
            # The decision may have just recomputed an earlier scan. Show
            # the same verdict in the summary and the ranking ballot.
            latest = History([*rounds[:-1], {**row, "teacher": guide}])
            return ask(args, path, dialogue, "rank", RANK,
                       {**context, "history": latest.context(),
                        "purpose": purpose, "latest_summary": guide["summary"],
                        "eligible": {i:{**summary(f), "model_id": model_id(f["model"]),
                                        "fit_ids": latest.by_model[model_id(f["model"])]}
                                     for i,f in ballot.items()}},
                       [], partial(ranking, eligible=ballot))
        return global_rank(eligible, ask_rank)

    decide([*rounds[:-1], {**row, "teacher": guide}], guide, current, rank, args)
    write_json(audit_file(pwa, row["directory"] + ".guide.json"), guide)
    return guide
