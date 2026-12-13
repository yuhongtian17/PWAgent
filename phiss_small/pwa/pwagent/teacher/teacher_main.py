"""Review one completed fit or scan and issue the guide for the next Student decision."""

from functools import partial

from pwagent.system.json_writer import write_json
from pwagent.system.utils import (
    ask,
    audit_file,
    read_json,
    select_file,
    trajectory_file,
)
from pwagent.teacher.teacher_api_validator import (
    explanation,
    scan_decision,
    suggestions,
    validate_fit,
)
from pwagent.teacher.teacher_prompt import FIT, GUIDE
from pwagent.teacher.teacher_utils import (
    fit_records,
    fit_sources,
    fit_summary,
    original_plot,
    plot_paths,
)


def review(pwa, rd, stage, directory, capped, args):
    ledger = read_json(select_file(pwa))
    previous = ledger["rounds"][-1]["model"]
    names = ledger["candidates"]
    records = fit_records(directory, names, previous, args.cvg_thr)
    sources = fit_sources(pwa, directory.name, records)
    trajectory = read_json(trajectory_file(pwa))
    context = {
        "rd": rd,
        "analysis_stage": stage,
        "candidates": names,
        "previous_model": previous,
        "cvg_thr": args.cvg_thr,
        "states_thr": args.states_thr,
    }
    path = audit_file(pwa, directory.name + ".audit.json")
    dialogue, fits = [], {}
    for ident, record in records.items():
        images = []
        for plot in plot_paths(pwa / ident):
            images.extend(original_plot(plot, plot.relative_to(pwa).as_posix()))
        payload = {
            **context,
            "fit_id": ident,
            "fit": record,
            "prior_summaries": [
                r["teacher"]["summary"]
                for r in trajectory["rounds"]
                if r.get("teacher")
            ],
        }
        assessment = ask(
            args,
            path,
            dialogue,
            "read_fit",
            FIT,
            payload,
            images,
            partial(validate_fit, fit=record, cvg_thr=args.cvg_thr),
        )
        fits[ident] = {**fit_summary(record), **assessment}

    def validate(answer):
        advice = suggestions(answer, sources, previous, names)
        result = {
            "summary": explanation(answer, "summary"),
            "suggestions": advice,
            "fits": fits,
        }
        passed = all(
            f["single_check"] == "pass"
            for f in fits.values()
            if f["operation"] == "baseline"
        )
        if stage == "combine_judge":
            decision = scan_decision(answer, fits, args.states_thr)
            result.update(decision)
            passed = passed and decision["scan_supported"]
            for ident, entry in decision["effects"].items():
                if entry["edit"] in decision["required_edit"] and not any(
                    entry["edit"] in item["edit"] for item in advice
                ):
                    advice.append(
                        {
                            "edit": [entry["edit"]],
                            "files": [f"{ident}/fit.log"],
                            "reason": entry["reason"],
                        }
                    )
        signal = (
            "refine"
            if stage == "single_refine"
            else ("pass" if passed else "limit" if capped else "retry")
        )
        return {"rd": rd, "analysis_stage": stage, "signal": signal, **result}

    payload = {
        **context,
        "fits": fits,
        "trajectory": trajectory,
        "available_files": list(sources),
    }
    guide = ask(args, path, dialogue, "guide", GUIDE, payload, [], validate)
    write_json(audit_file(pwa, directory.name + ".guide.json"), guide)
    return guide
