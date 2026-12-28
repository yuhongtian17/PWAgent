"""Initial selection, evidence rereading and history-aware proposals."""
from functools import partial
from warnings import warn

from pwagent.student.student_api_validator import baseline, initial, observations, proposals
from pwagent.student.student_prompt import BASELINE, INITIAL, PROPOSE, READ
from pwagent.student.student_utils import read_source, seed_model
from pwagent.system.charts import initial_charts
from pwagent.system.history import History
from pwagent.system.queueing import previous, profile, remaining
from pwagent.system.utils import ask, audit_file, read_yaml, state_file
from pwagent.teacher.teacher_utils import evidence_index, original_plot


def reread(pwa, guide, args, path, dialogue, history):
    sources, _ = evidence_index(pwa, history.fits)
    requested = {f for item in guide["suggestions"] for f in item["files"]}
    # Reread a small pair of contrasting products when the examples change.
    topics = guide["topics"] if guide["signal"] == "retry" else {}
    for info in topics.values():
        examples = info["examples"][:2]
        channel = info.get("channel")
        file = ("figure/m_" + channel + ".png" if channel else
                "fit_frac.csv" if info.get("waves") else "fit.log")
        requested.update(f"{i}/{file}" for i in examples)
    # Retain the current batch's primary evidence even without suggested files.
    for ident, fit in guide["fits"].items():
        if fit["operation"] == "baseline" or fit["operation"] == "single":
            requested.add(f"{ident}/fit.log")
            if fit["operation"] == "single":
                requested.update(f for f in sources if f.startswith(ident + "/figure/"))
    missing = sorted(requested - sources.keys())
    # Reuse previous independent Student observations of immutable products.
    result = {f:history.observations[f] for f in requested if f in history.observations and f in sources}
    if missing:
        warn(f"Unavailable files in guide: {missing}", stacklevel=2)
    available = sorted((requested & sources.keys()) - result.keys())
    # Each independent API request must carry its own line-style key.
    linked = {f.split("/figure/")[0]+"/figure/legend.png"
              for f in available if "/figure/" in f and not f.endswith("/legend.png")}
    available = [f for f in available if f not in linked]
    for start in range(0, len(available), 4):
        files = available[start : start + 4]
        documents, images = {}, []
        for name in files:
            try:
                doc, parts = read_source(sources[name], name, args.uncvg_thr)
            except (OSError, ValueError, UnicodeError, EOFError) as exc:
                warn(f"Skipping unreadable {name}: {exc}", stacklevel=2)
                missing.append(name)
                continue
            documents[name] = doc
            images.extend(parts)
        for name in list(documents):
            if "/figure/" not in name:
                continue
            legend = name.split("/figure/")[0] + "/figure/legend.png"
            if legend in sources and legend not in documents:
                images.extend(original_plot(sources[legend], legend))
                documents[legend] = "Shared style key for the plots from this fit."
        if documents:
            context = {
                "candidates": guide["candidate_ids"],
                "files": list(documents),
                "documents": documents,
            }
            result.update(
                ask(
                    args,
                    path,
                    dialogue,
                    "reread",
                    READ,
                    context,
                    images,
                    partial(observations, names=documents),
                )
            )
    return {"observations": result, "unavailable_files": missing,
            "missing_observations": sorted(requested - result.keys() - set(missing))}


def compact(guide):
    # The Student needs the conclusions and revisions, not the screening roll call.
    result = {k:guide[k] for k in ("suggestions","summary","blockers","scan_counts",
              "effects","reassessments","signal","budget") if k in guide}
    if guide["signal"] == "retry":
        result["topics"] = guide["topics"]
    result["fits"] = {i:{k:f[k] for k in ("model_id","model","single_check","summary","diagnostics",
                       "nll","free_parameters","aic","significance") if k in f}
                      for i,f in guide["fits"].items()}
    return result


def choose(pwa, names, rounds, args):
    rd = len(rounds)
    path = audit_file(pwa, f"student_{rd}.audit.json")
    seed = state_file(pwa, "init")
    if not rd and seed.is_file():
        ids = seed_model(seed, names)
        return {"models": [{"edit": ids, "model": ids}], "method": "copy_init",
                "source": seed.name}
    context = {"task": "propose_single_fits", "rd": rd, "candidates": names, "max_models": len(names)+1,
               "resonances": read_yaml(pwa/"config/Resonances.yaml")}
    dialogue, images, evidence = [], [], {}
    context["candidate_ids"] = {str(i): n for i, n in enumerate(names, 1)}
    if not rd:
        charts = initial_charts(args.data_dir, pwa/"config/config_phiss.yaml", path.parent)
        context.update(analysis_stage="single_init", charts=[p.name for p in charts])
        for chart in charts:
            images.extend(original_plot(chart, chart.name))
        prompt, validate = INITIAL, partial(initial, names=names)
    else:
        row = rounds[-1]
        guide = row["teacher"]
        if guide["signal"] != "retry":
            raise ValueError("Single-fit proposals require a retry signal")
        history = History(rounds)
        focus = set(guide["reassessments"])
        for item in guide["suggestions"]:
            focus.add(item["base"])
            focus.update(item["prior_ids"])
        for info in guide["topics"].values():
            focus.update(info["examples"])
        evidence = reread(pwa, guide, args, path, dialogue, history)
        context.update(analysis_stage=guide["analysis_stage"], guide=compact(guide),
                       history=history.context(focus), model_index=history.catalog(),
                       **evidence)
        prompt = PROPOSE
        validate = partial(proposals, names=names, history=history, guide=guide)
    result = ask(args, path, dialogue, "selection", prompt, context, images, validate)
    return {**result, "method": "student_proposals", "audit": path.name,
            "observations": evidence.get("observations", {})}


def select_baseline(pwa, names, rounds, args):
    """Student has sole authority over the next new full scan."""
    row = rounds[-1]
    guide = row["teacher"]
    if guide["signal"] != "choose_baseline" or guide["analysis_stage"] != "combine_judge":
        raise ValueError("Priority ranking is only for the second half of combine_judge")
    history = History(rounds)
    path = audit_file(pwa, f"baseline_{len(rounds)}.audit.json")
    dialogue = []
    evidence = reread(pwa, guide, args, path, dialogue, history)
    eligible = history.unscanned()
    size = min(remaining(rounds, args.combine_judge_max_rd), len(eligible))
    if not size:
        raise ValueError("No unscanned fitted model or full-scan budget remains")
    context = {"task": "rank_scan_baselines", "analysis_stage": "combine_judge", "rd": len(rounds),
               "candidate_ids": guide["candidate_ids"], "guide": compact(guide),
               "budget": guide["budget"], "required_length": size,
               "passing_slots": min(size,sum(f["single_check"] == "pass" for f in eligible.values())),
               "previous": previous(history, eligible),
               "scanned_model_ids": sorted(history.scanned),
               "scan_guidance": history.scan_guidance(), "eligible": profile(history, eligible, args),
               **evidence}
    choice = ask(args, path, dialogue, "baseline", BASELINE, context, [],
                 partial(baseline, history=history, guide=guide, eligible=eligible, size=size))
    return {**choice, "method": "student_baseline", "audit": path.name,
            "observations": evidence["observations"]}
