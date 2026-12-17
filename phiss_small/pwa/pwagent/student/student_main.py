"""Initial selection, evidence rereading and history-aware proposals."""
from functools import partial
from warnings import warn

from pwagent.student.student_api_validator import initial, observations, proposals
from pwagent.student.student_prompt import INITIAL, PROPOSE, READ
from pwagent.student.student_utils import read_source, seed_model
from pwagent.system.charts import initial_charts
from pwagent.system.history import History
from pwagent.system.utils import ask, audit_file, read_yaml, state_file
from pwagent.teacher.teacher_utils import fit_sources, original_plot


def reread(pwa, directory, guide, args, path, dialogue, history):
    sources = fit_sources(pwa, directory.name, guide["fits"])
    requested = {f for item in guide["suggestions"] for f in item["files"]}
    # Reread a small pair of contrasting products when the examples change.
    seen = {(a["topic"], i) for a in history.audits for i in a["fit_ids"]}
    for topic, info in guide["topics"].items():
        examples = info["examples"][:2]
        channel = info.get("channel")
        file = ("figure/m_" + channel + ".png" if channel else
                "fit_frac.csv" if info.get("waves") else "fit.log")
        requested.update(f"{i}/{file}" for i in examples if (topic, i) not in seen)
    for ident in {f.rsplit("/figure/", 1)[0] if "/figure/" in f else f.rsplit("/", 1)[0]
                  for f in requested}:
        if ident in history.fits and ident not in guide["fits"]:
            sources.update(fit_sources(pwa, ident.split("/")[0], [ident]))
    # Retain the current batch's primary evidence even without suggested files.
    for ident, fit in guide["fits"].items():
        if fit["operation"] == "baseline" or fit["operation"] == "single":
            requested.add(f"{ident}/fit.log")
            if fit["operation"] == "single":
                requested.update(f for f in sources if f.startswith(ident + "/figure/"))
    missing = sorted(requested - sources.keys())
    result = {}
    if missing:
        warn(f"Unavailable files in guide: {missing}", stacklevel=2)
    available = sorted(requested & sources.keys())
    for start in range(0, len(available), 4):
        files = available[start : start + 4]
        documents, images = {}, []
        for name in files:
            try:
                doc, parts = read_source(sources[name], name, args.cvg_thr)
            except (OSError, ValueError, UnicodeError, EOFError) as exc:
                warn(f"Skipping unreadable {name}: {exc}", stacklevel=2)
                missing.append(name)
                continue
            documents[name] = doc
            images.extend(parts)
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


def choose(pwa, names, rounds, args):
    rd = len(rounds)
    path = audit_file(pwa, f"student_{rd}.audit.json")
    seed = state_file(pwa, "init")
    if not rd and seed.is_file():
        ids = seed_model(seed, names)
        return {"models": [{"edit": ids, "model": ids}], "method": "copy_init",
                "source": seed.name}
    context = {"rd": rd, "candidates": names,
               "resonances": read_yaml(pwa/"config/Resonances.yaml")}
    dialogue, images = [], []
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
        history = History(rounds)
        focus = set(guide["reassessments"])
        for item in guide["suggestions"]:
            focus.add(item["base"])
            focus.update(item["prior_ids"])
        for info in guide["topics"].values():
            focus.update(info["examples"])
        evidence = reread(pwa, pwa/row["directory"], guide, args, path, dialogue, history)
        context.update(analysis_stage=guide["analysis_stage"], guide=guide,
                       history=history.context(focus), model_index=history.catalog(),
                       max_models=27, **evidence)
        prompt = PROPOSE
        validate = partial(proposals, names=names, history=history, guide=guide, retained=set())
    result = ask(args, path, dialogue, "selection", prompt, context, images, validate)
    return {**result, "method": "select", "audit": path.name}
