"""Assess fits with matched evidence, then resolve the next workflow action."""
from functools import partial

from pwagent.system.history import History, brief, delta, stage_of
from pwagent.system.json_writer import write_json
from pwagent.system.utils import ask, audit_file, difference
from pwagent.teacher.teacher_api_validator import (
    explanation, ranking, scan_decision, suggestions, validate_fit,
)
from pwagent.teacher.teacher_prompt import FIT, RANK, SCAN, SINGLE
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
    return {**brief(fit), **{k: fit[k] for k in ("summary", "evidence", "review_reason")
                             if k in fit}}


def compare(fit, other):
    return {**brief(other), "edit_from_current": difference(fit["model"], other["model"]),
            "other_minus_current": delta(other, fit)}


def assess(pwa, args, path, dialogue, context, ident, record, comparisons,
           previous=None, source=None):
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


def reassess(pwa, args, path, dialogue, context, history, fits):
    """Only re-open undecided records when a new direct comparison exists."""
    changes = {}
    for ident, old in history.fits.items():
        if old["single_check"] != "uncertain" or old["stage"] != context["analysis_stage"]:
            continue
        links = {k: {**compare(old, f), "summary": f["summary"], "evidence": f["evidence"]}
                 for k, f in fits.items() if f["model"] and f["outcome"] == "fitted"
                 and len(difference(old["model"], f["model"])) <= 1}
        if not links:
            continue
        product = read_fit_product(pwa / ident, args.cvg_thr)
        if not product["success"] or product["nll"] != old["nll"]:
            raise ValueError(f"Cannot reopen missing or altered fit {ident}")
        record = {**product, "model": old["model"], "operation": old["operation"]}
        extra = {**context, "backend": old["backend"], "reassessing": ident}
        if old.get("paired_with"):
            extra["original_fast_assessment"] = review_entry(history.fits[old["paired_with"]])
        result = assess(pwa, args, path, dialogue, extra, ident, record, links, old,
                        old.get("paired_with"))
        changes[ident] = {**result, "compared_with": list(links)}
    return changes


def decide(row, guide, history, rank):
    """A reconsidered original can advance only with its own passing fast source."""
    stage = guide["analysis_stage"]
    guide["signal"] = "retry"
    if row["kind"] == "scan":
        baselines = [f for f in guide["fits"].values() if f["operation"] == "baseline"]
        if (len(baselines) == 2 and all(f["single_check"] == "pass" for f in baselines)
                and guide["scan_supported"]):
            guide["signal"] = "pass"
        return
    if stage == "single_judge":
        for ident in [*guide["fits"], *guide["reassessments"]]:
            fit = history.fits[ident]
            if (fit["backend"] == "tf_pwa" and fit["single_check"] == "pass"
                    and history.fits[fit["paired_with"]]["single_check"] == "pass"):
                guide.update(signal="verified", verified_source={"id": ident, "model": fit["model"]})
                return
    eligible = history.eligible(stage)
    if eligible:
        guide.update(signal="selected", choice=rank(eligible))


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
               "history": history.context(), "selection": row["selection"]}
    context["proposals"] = {m["id"]: m for m in row["models"] if "reason" in m}
    summaries = {k: fit_summary(f) for k, f in records.items()}
    for ident, record in records.items():
        source = matched_source(row, ident, record, history)
        peers = {k: compare(record, history.fits[k]) for k in history.related(record["model"])}
        peers.update({k: compare(record, f) for k, f in summaries.items()
                      if k != ident and len(difference(record["model"], f["model"])) <= 1})
        assessment = assess(pwa, args, path, dialogue, context, ident, record,
                            peers, history.fits.get(source), source)
        fits[ident] = {**summaries[ident], **assessment}
        if source:
            fits[ident].update(paired_with=source, original_minus_fast=delta(record, history.fits[source]))
            if scan and record["operation"] != "baseline":
                paired_effects[ident] = history.fits[source]["effect"]

    revisions = reassess(pwa, args, path, dialogue, context, history, fits)
    guide = {"rd": row["rd"], "analysis_stage": stage, "fits": fits,
             "reassessments": revisions, "signal": "retry", "challenging_edits": []}
    current = History([*rounds[:-1], {**row, "teacher": guide}])
    focus = {i for f in fits.values() for i in history.related(f["model"])}
    memory = current.context(focus)
    # Only offer files that Student can actually retrieve.
    sources = fit_sources(pwa, row["directory"], fits)
    for ident in memory["leaders_and_comparisons"]:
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
                      "available_files": list(sources)}, [], validate))

    def rank(eligible):
        return ask(args, path, dialogue, "rank", RANK,
                   {**context, "history": memory,
                    "eligible": {i: review_entry(f) for i, f in eligible.items()}},
                   [], partial(ranking, eligible=eligible))

    decide(row, guide, current, rank)
    write_json(audit_file(pwa, row["directory"] + ".guide.json"), guide)
    return guide
