"""One assessment per measured fit, then a batch guide and optional ranking."""
from functools import partial

from pwagent.system.json_writer import write_json
from pwagent.system.utils import ask, audit_file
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


def eligible_models(rounds, fits):
    """After a refit failure, offer the next passing member of the fast batch."""
    row = rounds[-1]
    if row["analysis_stage"] == "combine_judge":
        pool = {}
        for older in rounds[:-1]:
            if older["analysis_stage"] == "combine_judge":
                pool.update(older["teacher"]["fits"])
        pool.update(fits)
    elif row["backend"] == "tf_pwa":
        attempted = set()
        for item in reversed(rounds):
            if item["backend"] == "fast":
                pool = {k: f for k, f in item["teacher"]["fits"].items()
                        if tuple(f["model"]) not in attempted}
                break
            attempted.add(tuple(item["models"][0]["model"]))
        else:
            raise ValueError("Reference fit has no preceding fast batch")
    else:
        pool = fits
    return {k: f for k, f in pool.items() if f["single_check"] == "pass" and f["model"]}


def review(pwa, names, rounds, args):
    row = rounds[-1]
    stage = "single_judge" if row["analysis_stage"] == "single_init" else row["analysis_stage"]
    scan = row["kind"] == "scan"
    records = read_results(pwa, row, names, args.cvg_thr)
    sources = fit_sources(pwa, row["directory"], records)
    path = audit_file(pwa, row["directory"] + ".audit.json")
    dialogue, fits = [], {}
    context = {
        "rd": row["rd"], "analysis_stage": stage, "backend": row["backend"],
        "candidates": names, "cvg_thr": args.cvg_thr, "states_thr": args.states_thr,
        "prior_summaries": [r["teacher"]["summary"] for r in rounds[:-1]],
    }
    for ident, record in records.items():
        images = []
        for plot in plot_paths(pwa / ident):
            images.extend(original_plot(plot, plot.relative_to(pwa).as_posix()))
        assessment = ask(
            args, path, dialogue, "read_fit", FIT,
            {**context, "fit_id": ident, "fit": record}, images,
            partial(validate_fit, fit=record, cvg_thr=args.cvg_thr),
        )
        fits[ident] = {**fit_summary(record), **assessment}

    def validate(answer):
        advice = suggestions(answer, sources, [m["model"] for m in row["models"]], names)
        result = {"summary": explanation(answer, "summary"), "suggestions": advice, "fits": fits}
        if scan:
            decision = scan_decision(answer, fits, args.states_thr)
            result.update(decision)
            for ident, entry in decision["effects"].items():
                if entry["edit"] in decision["required_edit"] and not any(
                    entry["edit"] in item["edit"] for item in advice
                ):
                    advice.append({"edit": [entry["edit"]], "files": [f"{ident}/fit.log"],
                                   "reason": entry["reason"]})
        return result

    guide = ask(args, path, dialogue, "guide", SCAN if scan else SINGLE,
                {**context, "fits": fits, "available_files": list(sources)}, [], validate)
    guide.update(rd=row["rd"], analysis_stage=stage, signal="retry")
    if scan:
        baselines = [v for v in fits.values() if v["operation"] == "baseline"]
        if len(baselines) == 2 and all(f["single_check"] == "pass" for f in baselines) and guide["scan_supported"]:
            guide["signal"] = "pass"
    elif row["backend"] == "tf_pwa" and next(iter(fits.values()))["single_check"] == "pass":
        guide["signal"] = "pass"
    else:
        eligible = eligible_models(rounds, fits)
        if eligible:
            pick = ask(args, path, dialogue, "rank", RANK, {**context, "eligible": eligible},
                       [], partial(ranking, eligible=eligible))
            guide.update(signal="selected", choice=pick)
    write_json(audit_file(pwa, row["directory"] + ".guide.json"), guide)
    return guide
