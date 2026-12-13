"""Select the next amplitude and write the numbered selection before emitting its YAML."""

from functools import partial
from warnings import warn

from pwagent.student.student_api_validator import observations, validate_selection
from pwagent.student.student_prompt import BEST, INITIAL, READ, REFINE
from pwagent.student.student_utils import read_source, read_source_data, seed_model
from pwagent.system.json_writer import atomic_output, write_json, write_states
from pwagent.system.utils import (
    ask,
    audit_file,
    expand,
    model_ids,
    read_json,
    read_states,
    read_yaml,
    select_file,
    state_file,
    trajectory_file,
)
from pwagent.teacher.teacher_utils import fit_sources


def reread(pwa, directory, guide, args, path, dialogue):
    sources = fit_sources(pwa, directory.name, guide["fits"])
    requested = {f for item in guide["suggestions"] for f in item["files"]}
    # Include a baseline even if the guide gave no usable citations.
    for ident, fit in guide["fits"].items():
        if fit["operation"] == "baseline":
            requested.add(f"{ident}/fit.log")
            if directory.name.startswith("output_"):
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
                "suggestions": guide["suggestions"],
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
    return {"observations": result, "unavailable_files": missing}


def choose(pwa, rd, stage, directory, signal, args):
    ledger = read_json(select_file(pwa))
    if len(ledger["rounds"]) != rd:
        raise ValueError(f"Selection ledger out of sequence at round {rd}")
    names = ledger["candidates"]
    previous = ledger["rounds"][-1]["model"] if rd else []
    best = stage == "combine_judge" and signal in ("pass", "limit")
    target = state_file(pwa, "best" if best else rd)
    seed = state_file(pwa, "init")
    if stage == "single_init" and seed.is_file():
        model = seed_model(seed, names)
        selected = {
            "edit": model,
            "model": model,
            "method": "copy_init",
            "source": seed.name,
        }
    elif signal == "pass":
        prior_yaml = state_file(pwa, rd - 1)
        if model_ids(names, read_states(prior_yaml)) != previous:
            raise ValueError(f"Accepted fit disagrees with {prior_yaml}")
        selected = {
            "edit": [],
            "model": previous,
            "method": "copy_passed",
            "source": state_file(pwa, rd - 1).name,
        }
    else:
        trajectory = read_json(trajectory_file(pwa))
        path = audit_file(pwa, target.with_suffix(".audit.json").name)
        dialogue = []
        context = {
            "rd": rd,
            "analysis_stage": stage,
            "candidates": names,
            "previous_model": previous,
            "selection": ledger,
            "trajectory": trajectory,
        }
        guide = eligible = None
        if signal == "limit":
            eligible = {}
            for row in trajectory["rounds"]:
                for ident, fit in row.get("teacher", {}).get("fits", {}).items():
                    if fit["model"] and fit["outcome"] != "incomplete":
                        eligible[ident] = fit
            if not eligible:
                raise ValueError(
                    "No historical fitted models available at the round limit"
                )
            context["eligible"] = eligible
            prompt = BEST
        elif stage == "single_init":
            context["source_data"] = read_source_data(
                args.data_dir, pwa / "config/config_phiss.yaml"
            )
            prompt = INITIAL
        else:
            guide = read_json(audit_file(pwa, directory.name + ".guide.json"))
            context.update(
                guide=guide, **reread(pwa, directory, guide, args, path, dialogue)
            )
            prompt = REFINE
        properties = pwa / "config/Resonances.yaml"
        if properties.is_file():
            context["resonances"] = read_yaml(properties)
        selected = ask(
            args,
            path,
            dialogue,
            "selection",
            prompt,
            context,
            [],
            partial(
                validate_selection,
                stage=stage,
                ledger=ledger,
                guide=guide,
                eligible=eligible,
            ),
        )
        selected.update(
            method="rank" if signal == "limit" else "select", audit=path.name
        )
    entry = {"rd": rd, "edit": selected["edit"], "model": selected["model"]}
    ledger["rounds"].append(entry)
    write_json(select_file(pwa), ledger)
    if signal == "pass":
        with atomic_output(target) as stream:
            stream.write(prior_yaml.read_text(encoding="utf-8"))
    else:
        write_states(target, expand(names, entry["model"]))
    return {**selected, "file": target.name}
