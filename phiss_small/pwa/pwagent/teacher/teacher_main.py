"""Assess fits with matched evidence, then resolve the next workflow action."""
from collections import defaultdict
from functools import partial

from pwagent.system.history import (
    History, brief, delta, key, priority, stability_risk, stage_of, usable, used,
)
from pwagent.system.json_writer import write_json
from pwagent.system.utils import ask, audit_file, difference
from pwagent.teacher.teacher_api_validator import (
    DIAGNOSTICS, explanation, history_screen, ranking, scan_decision, suggestions, validate_fit,
)
from pwagent.teacher.teacher_prompt import FIT, HISTORY, RANK, SCAN, SINGLE
from pwagent.teacher.teacher_utils import (
    fit_records, fit_sources, fit_summary, original_plot, plot_paths, read_fit_product,
)


def read_results(pwa, row, names, threshold):
    directory = pwa / row["directory"]
    if row["kind"] == "scan":
        return fit_records(directory, names, row["models"][0]["model"], threshold)
    return {
        item["id"]: {"operation": "single", "model": item["model"],
                     **read_fit_product(pwa / item["id"], threshold)}
        for item in row["models"]
    }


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
    data = {**context, "fit_id": ident, "fit": record, "comparisons": comparisons}
    if previous:
        data["previous_assessment"] = review_entry(previous)
    if source:
        other = read_fit_product(pwa / source, args.cvg_thr)
        data["fast_counterpart"] = {"fit_id": source, "product": other,
                                    "original_minus_fast": delta(record, other)}
        images += images_for(pwa, source)
    step = "reassess" if "reassessing" in context else "read_fit"
    return ask(args, path, dialogue, step, FIT, data, images,
               partial(validate_fit, fit=record, cvg_thr=args.cvg_thr, previous=previous,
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
    fields = ("model", "backend", "outcome", "aic", "nll", "free_parameters", "convergence",
              "net_interference", "broad_agreement", "diagnostics", "single_check",
              "summary", "evidence", "paired_with", "fixed_convergence", "revised_at")
    def digest(f):
        return {field: f[field] for field in fields if field in f}

    fresh = {i: digest(f) for i, f in fits.items()}
    pages = []
    # Page size limits only the context of each independent request.
    ids = list(history.fits)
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
        return (key(f["model"]), f["backend"])

    records = {**history.fits, **fits}
    candidates = []
    for ident, old in history.fits.items():
        if not usable(old):
            continue
        explicit, reason = pending.get(ident, ([], "New matched comparison"))
        seen = {evidence_id(records[j]) for i in history.ids[key(old["model"])]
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
        chosen.setdefault(key(records[ident]["model"]), (ident, links, reason))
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
        product = read_fit_product(pwa / ident, args.cvg_thr)
        if not product["success"] or product["nll"] != old["nll"]:
            raise ValueError(f"Cannot reopen missing or altered fit {ident}")
        record = {**product, "model": old["model"], "operation": old["operation"]}
        extra = {**context, "backend": old["backend"], "reassessing": ident,
                 "review_trigger": reason, "original_stage": old["stage"]}
        result = assess(pwa, args, path, dialogue, extra, ident, record, links, old,
                        old.get("paired_with"))
        changes[ident] = {**result, "compared_with": comparisons, "trigger": reason}
    return changes


def decide(row, guide, history, rank, at_limit=False):
    stage = guide["analysis_stage"]
    guide["signal"] = "retry"
    if row["kind"] == "scan":
        baselines = [f for f in guide["fits"].values() if f["operation"] == "baseline"]
        if (len(baselines) == 2 and all(f["single_check"] == "pass" for f in baselines)
                and guide["scan_supported"]):
            guide["signal"] = "pass"
        return
    if stage == "single_judge":
        for ident, fit in history.fits.items():
            if (fit["backend"] == "tf_pwa" and fit["single_check"] == "pass"
                    and history.fits[fit["paired_with"]]["single_check"] == "pass"):
                guide.update(signal="verified", verified_source={"id": ident, "model": fit["model"]})
                return
    fallback = stage == "single_judge" and at_limit
    eligible = history.eligible(stage, fallback)
    if eligible:
        guide.update(signal="fallback" if fallback else "selected", choice=rank(eligible))
    elif fallback or stage == "combine_judge":
        raise RuntimeError("No nonempty model has a successful finite fit to scan.")


def global_rank(eligible, ask_rank):
    """Bound each request without discarding any eligible model before Teacher review."""
    groups = defaultdict(list)
    for ident, fit in eligible.items():
        groups[key(fit["model"])].append(ident)
    # Put repeated attempts adjacent. Only the Teacher selects and advances winners.
    pool = [i for group in groups.values() for i in group]
    while len(pool) > 48:
        winners = []
        for start in range(0, len(pool), 48):
            ballot = {i: eligible[i] for i in pool[start:start+48]}
            winners.append(ask_rank(ballot, "shortlist")["source"])
        pool = winners
    return ask_rank({i: eligible[i] for i in pool}, "final")


def review(pwa, names, rounds, args):
    row = rounds[-1]
    stage = stage_of(row)
    scan = row["kind"] == "scan"
    records = read_results(pwa, row, names, args.cvg_thr)
    history = History(rounds[:-1])
    path = audit_file(pwa, row["directory"] + ".audit.json")
    dialogue, fits, paired_effects = [], {}, {}
    context = {"rd": row["rd"], "analysis_stage": stage, "backend": row["backend"],
               "candidates": names, "numerical_minority_test": args.states_thr > 0,
               "candidate_ids": {str(i): n for i, n in enumerate(names, 1)}}
    summaries = {k: fit_summary(f) for k, f in records.items()}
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
            fields = ("model", "backend", "nll", "aic", "free_parameters",
                      "convergence", "net_interference", "largest_cancellation")
            peers = {k: {field: f[field] for field in fields if field in f}
                     for k, f in controls.items()}
        assessment = assess(pwa, args, path, dialogue, context, ident, record,
                            peers, history.fits.get(source), source)
        fits[ident] = {**summaries[ident], **assessment, "backend": row["backend"],
                       "fixed_convergence": args.cvg_thr > 0}
        if source:
            fits[ident].update(paired_with=source, original_minus_fast=delta(record, history.fits[source]))
            if scan and record["operation"] != "baseline":
                paired_effects[ident] = history.fits[source]["effect"]

    if stage == "single_judge":
        pages = screen_history(args, path, dialogue, context, history, fits, row["selection"])
        queue = [(i, item["compared_with"], item["reason"])
                 for page in pages for i, item in page["reopen"].items()]
    else:
        pages = []
        queue = review_queue(history, fits, row["selection"])
    revisions = reassess(pwa, args, path, dialogue, context, history, fits, queue)
    guide = {"rd": row["rd"], "analysis_stage": stage, "fits": fits,
             "history_screen": pages, "reassessments": revisions, "signal": "retry", "challenging_edits": []}
    current = History([*rounds[:-1], {**row, "teacher": guide}])
    guide["candidate_ids"] = context["candidate_ids"]
    guide["topics"] = current.topics()
    focus = {i for f in fits.values() for i in history.related(f["model"])}
    focus.update(i for t in guide["topics"].values() for i in t["examples"])
    memory = current.context(focus)
    # Only offer files that Student can actually retrieve.
    sources = fit_sources(pwa, row["directory"], fits)
    for ident in [*memory["leaders"], *memory["direct_comparisons"]]:
        if ident not in fits:
            sources.update(fit_sources(pwa, ident.split("/")[0], [ident]))

    def validate(answer):
        advice = suggestions(answer, sources, current, names)
        result = {"summary": explanation(answer, "summary"), "suggestions": advice}
        if scan:
            result.update(scan_decision(answer, fits, args.states_thr, paired_effects))
            # Surface every challenge for a reasoned Student decision, including rejections.
            for ident, effect in result["effects"].items():
                if effect["edit"] not in result["challenging_edits"]:
                    continue
                target = fits[ident]["model"]
                if not target or any(item["model"] == target for item in advice):
                    continue
                base = ident.rsplit("/", 1)[0] + "/combo_0000"
                log = ident + "/fit.log"
                extra = {"base": base, "action": "compare" if current.count(target) > 1 else "fit",
                         "edit": [effect["edit"]], "reason": effect["reason"],
                         "files": [log] if log in sources else []}
                advice.extend(suggestions({"suggestions": [extra]}, sources, current, names))
        return result

    guide.update(ask(args, path, dialogue, "guide", SCAN if scan else SINGLE,
                     {**context, "history": memory, "fits": fits, "reassessments": revisions,
                      "model_index": current.catalog(), "paired_effects": paired_effects,
                      "history_findings": [page["summary"] for page in pages],
                      "topics": guide["topics"], "selection": row["selection"],
                      "available_files": list(sources)}, [], validate))

    at_limit = stage == "single_judge" and used(rounds, stage) >= args.single_judge_max_rd

    def rank(eligible):
        def ask_rank(ballot, phase):
            return ask(args, path, dialogue, "rank", RANK,
                       {**context, "history": current.context(), "phase": phase,
                        "single_limit": at_limit, "latest_summary": guide["summary"],
                        "eligible": {i: review_entry(f) for i, f in ballot.items()}},
                       [], partial(ranking, eligible=ballot))
        return global_rank(eligible, ask_rank)

    decide(row, guide, current, rank, at_limit)
    write_json(audit_file(pwa, row["directory"] + ".guide.json"), guide)
    return guide
