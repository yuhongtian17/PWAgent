"""Validate fit-specific recommendations and reattach the requested fit products."""

from warnings import warn

import numpy as np

from analyze_api import ask, audit_file
from generate_fix_prompt import READ_FILES
from read_fit_product import GROUPS, plot_measurement, mass_plot, original_plot, plot_paths, read_trials
from reply_fields import description
from state_catalog import expand, model_ids, valid_edits


def fit_sources(pwa, directory, fit_ids):
    root = (pwa / directory).resolve()
    if root.parent != pwa.resolve():
        raise ValueError(f"Invalid numbered fit directory: {directory}")
    sources = {}
    for ident in fit_ids:
        folder = (pwa / ident).resolve()
        if not folder.is_relative_to(root):
            raise ValueError(f"Invalid fit ID for {directory}: {ident}")
        files = [folder / name for name in ("fit.log", "fit_frac.csv", "fit_frac_err.csv",
                 "final_params.json", "error_matrix.npy", "error_matrix.txt")]
        for path in files + plot_paths(folder):
            if path.is_file() and path.resolve().is_relative_to(folder):
                sources[f"{ident}/{path.relative_to(folder).as_posix()}"] = path
    return sources


def cited_files(files, available):
    if isinstance(files, str):
        files = [files]
    if not isinstance(files, list) or not files:
        warn("No fit files cited for this issue", stacklevel=2)
        return []
    paths = []
    for name in files:
        if not isinstance(name, str) or name not in available:
            warn(f"Skipping unavailable fit product: {name!r}", stacklevel=2)
        elif name not in paths:
            paths.append(name)
    return paths


def failure_causes(result):
    if result["passed"]:
        return set()
    causes = {k for k, item in result["diagnostics"].items() if item["status"] != "absent"}
    if not causes and not result["baseline_single_passed"]:
        causes.add("baseline_fit")
    if result.get("uncertain_combos") or result.get("required_edits"):
        causes.add("scan")
    return causes


def cancellation_zones(regions, catalog, properties):
    zones = []
    for entry in regions:
        stem = entry["file"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
        group = next((g for g in GROUPS if stem.endswith("m_" + g)), None)
        if group is None:
            continue
        lo, hi = entry["mass_range_GeV"]
        members = []
        for wave in catalog[group]:
            pole = properties.get(wave, {})
            mass = pole.get("m0", pole.get("mass"))
            if wave in entry["waves"] or (isinstance(mass, (float, int)) and lo <= mass <= hi):
                members.append(wave)
        zones.append({"channel": group, "mass_range_GeV": [lo, hi], "members": members,
                      "partners": entry["waves"], "file": entry["file"]})
    return zones


def independent_deficits(reports, cancellations, catalog, properties):
    regions = []
    for report in reports.values():
        if report["diagnostics"]["underfitting"]["status"] != "present":
            continue
        regions.extend(report["dalitz_check"]["missing_regions"])
        for deficit in report["deficits"]:
            stem = deficit["file"].rsplit("/", 1)[-1].rsplit(".", 1)[0]
            channel = next((g for g in GROUPS if stem.endswith("m_" + g)), None)
            if channel:
                regions.append({"channel": channel,
                                "mass_range_GeV": [deficit["samples"][0][0], deficit["samples"][-1][0]]})
    separate = []
    for region in regions:
        lo, hi = region["mass_range_GeV"]
        if cancellations and all(
            r["channel"] != region["channel"] or hi < r["mass_range_GeV"][0] or lo > r["mass_range_GeV"][1]
            for r in cancellations
        ):
            candidates = []
            for wave in catalog[region["channel"]]:
                pole = properties.get(wave, {})
                mass = pole.get("m0", pole.get("mass"))
                width = pole.get("g0", pole.get("width", 0))
                if isinstance(mass, (int, float)) and isinstance(width, (int, float)):
                    if lo - abs(width) / 2 <= mass <= hi + abs(width) / 2:
                        candidates.append(wave)
            localized = {**region, "nearby_catalog_waves": candidates}
            if localized not in separate:
                separate.append(localized)
    return separate


def validate_advice(result, sources, baseline, candidates, records):
    causes = failure_causes(result)
    if not causes:
        result.pop("next_fit", None)
        return
    advice = result.get("next_fit")
    issues = advice.get("issues") if isinstance(advice, dict) else None
    if not isinstance(issues, dict):
        issues = {}
    previous = model_ids(candidates, baseline)
    current = {w for group in baseline.values() for w in group}
    files = []
    effective_issues = {}
    for cause in sorted(causes):
        raw = issues.get(cause)
        if not isinstance(raw, dict):
            warn(f"Missing next_fit suggestion for {cause}. Retaining the measured diagnosis.", stacklevel=2)
            raw = {}
        reason = description(raw, "reason", f"next_fit.issues.{cause}")
        if not reason:
            reason = result["diagnostics"].get(cause, {}).get("evidence") or result["summary"]
        items = raw.get("edits")
        suggested = valid_edits(items, previous, candidates) if isinstance(items, list) else []
        if not suggested:
            warn(f"No usable suggested edits for {cause}", stacklevel=2)
        ids = raw.get("wave_ids", [])
        if not isinstance(ids, list) or any(type(i) is not int or not 1 <= i <= len(candidates) for i in ids):
            warn(f"Ignoring malformed wave_ids for {cause}", stacklevel=2)
            ids = []
        ids = sorted(set(ids).union(abs(i) for i in suggested))
        waves = [w for group in expand(candidates, ids).values() for w in group]
        issue = {"reason": reason, "wave_ids": ids, "waves": waves, "edits": suggested}
        if raw.get("alternative_test"):
            issue["alternative_test"] = description(raw, "alternative_test")
        cited = cited_files(raw.get("files"), sources)
        if cause in ("underfitting", "overfitting"):
            for report in result["projection_checks"].values():
                cited.extend(d["file"] for d in report["deficits"] if d["file"] in sources)
                if report["dalitz_check"]["file"] in sources:
                    cited.append(report["dalitz_check"]["file"])
        related = set(waves)
        if cause == "pathological_interference":
            related.update(result["interference_waves"])
            cited.extend(f for f in result["interference_files"] if f in sources)
        for ident, fit in records.items():
            operation = fit.get("operation", "baseline")
            if operation == "baseline" and cause == "nonconvergence":
                if f"{ident}/fit.log" in sources:
                    cited.append(f"{ident}/fit.log")
            if operation not in ("add", "drop"):
                continue
            variant = {w for names in fit["states"].values() for w in names}
            if related.isdisjoint(current ^ variant):
                continue
            # Compare the named wave's own scan with its batch baseline, including
            # other plausible partners even when they were not the preferred edit.
            for source in (fit["baseline_id"], ident):
                if cause == "nonconvergence":
                    paths = [f"{source}/fit.log", f"{source}/final_params.json"]
                else:
                    paths = [f"{source}/figure/{n}" for n in records[source]["plots"] if mass_plot(n)]
                    if cause in ("underfitting", "overfitting", "scan"):
                        paths.extend(f"{source}/figure/{n}" for n in records[source]["plots"] if "dalitz_pull" in n)
                    paths.extend(f"{source}/{n}" for n in ("fit_frac.csv", "fit_frac_err.csv"))
                cited.extend(f for f in paths if f in sources)
        files.extend(cited)
        effective_issues[cause] = {**issue, "files": list(dict.fromkeys(cited))}
    result["next_fit"] = {"issues": effective_issues, "files": list(dict.fromkeys(files)),
                          "independent_deficits": result["independent_deficits"],
                          "cancellation_zones": result["cancellation_zones"]}


def reread_advice(journal, row, advice, args):
    prev = journal.rounds[row["rd"] - 1]
    sources = fit_sources(journal.pwa, prev["directory"], prev["fits"])
    findings = {}
    owners = {}
    for name in advice["files"]:
        if name not in sources:
            warn(f"Skipping missing recommended fit product: {name}", stacklevel=2)
            continue
        ident = name.split("/figure/")[0] if "/figure/" in name else name.rsplit("/", 1)[0]
        owners.setdefault(ident, []).append(name)
    for ident, files in owners.items():
        issues = {k: {"waves": v["waves"], "reason": v["reason"]} for k, v in advice["issues"].items()
                  if set(files).intersection(v["files"])}
        for offset in range(0, len(files), 3):
            names = files[offset:offset + 3]
            documents, images = {}, []
            readable = []
            for name in names:
                try:
                    doc, image = read_source(sources[name], name, args.cvg_thr, journal.pwa)
                except (OSError, UnicodeError, ValueError, IndexError) as exc:
                    warn(f"Skipping unreadable fit product {name}: {exc}", stacklevel=2)
                    continue
                readable.append(name)
                if doc is not None:
                    documents[name] = doc
                images.extend(image)
            names = readable
            if not names:
                continue
            context = {"measurement": ident, "files": names, "documents": documents, "issues": issues}
            path = audit_file(journal.pwa, f"parts/reread.{ident.replace('/', '.')}.{offset}.json")

            def validate(answer, names=names):
                observations = answer.get("observations", answer)
                result = {}
                for name in names:
                    value = description(observations, name, "observations")
                    if value:
                        result[name] = value
                return {"observations": result}

            reply = ask(args, path, journal.data["run_id"], row["rd"], "reread", READ_FILES,
                        context, images, validate, independent_part=True)
            findings.update(reply["observations"])
    return {"next_fit": advice, "reread_observations": findings}


def read_source(path, name, cvg_thr, pwa):
    document, images = None, []
    if path.parent.name == "figure":
        images.extend(original_plot(path, name))
        if mass_plot(path.name) or path.stem.endswith("dalitz_pull"):
            measured = plot_measurement(pwa, path)
            if measured is not None:
                document = measured
    elif path.name == "fit.log":
        starts, _ = read_trials(path.parent, include_starts=True, cvg_thr=cvg_thr)
        size = path.stat().st_size
        document = {"random_starts": starts, "size_bytes": size}
        with path.open("rb") as stream:
            if size <= 16384:
                document["text"] = stream.read().decode("utf-8", errors="replace")
            else:
                document["first_8_KiB"] = stream.read(8192).decode("utf-8", errors="replace")
                stream.seek(-8192, 2)
                document["last_8_KiB"] = stream.read().decode("utf-8", errors="replace")
    elif path.name.startswith("error_matrix."):
        try:
            matrix = np.load(path, allow_pickle=False) if path.suffix == ".npy" else np.loadtxt(path, ndmin=2)
            if matrix.size <= 400:
                document = {"shape": list(matrix.shape),
                            "entries": np.where(np.isfinite(matrix), matrix, None).tolist()}
            else:
                diag = matrix.diagonal()
                pairs = np.triu_indices_from(matrix, 1)
                scale = np.sqrt(np.maximum(diag, 0))
                denom = scale[pairs[0]] * scale[pairs[1]]
                corr = np.divide(matrix[pairs], denom, out=np.zeros_like(denom), where=denom > 0)
                indices = np.argsort(np.where(np.isfinite(corr), abs(corr), 0))[-12:][::-1]
                document = {"shape": list(matrix.shape), "all_finite": bool(np.isfinite(matrix).all()),
                            "largest_correlations": [[int(pairs[0][i]), int(pairs[1][i]), float(corr[i])]
                                                            for i in indices if np.isfinite(corr[i])]}
        except (ValueError, TypeError, EOFError) as exc:
            document = {"read_error": str(exc)}
    else:
        document = path.read_text(encoding="utf-8-sig")
    return document, images


def check_regions(advice, applied, candidates):
    """Flag unresolved local problems without prescribing a specific replacement."""
    if not advice["cancellation_zones"]:
        return
    outcomes = []
    for changes in applied:
        added = expand(candidates, [i for i in changes if i > 0])
        removed = expand(candidates, [-i for i in changes if i < 0])
        outcomes.append(({w for group in added.values() for w in group},
                         {w for group in removed.values() for w in group}))
    for zone in advice["cancellation_zones"]:
        local = set(zone["members"])
        partners = set(zone["partners"]) or local
        if not any(drop & partners and len(add & local) <= len(drop & local) for add, drop in outcomes):
            warn(f"Review cancellation partners and local wave count in {zone['file']} "
                 f"at {zone['mass_range_GeV']} GeV", stacklevel=2)
    for region in advice["independent_deficits"]:
        nearby = set(region["nearby_catalog_waves"])
        if nearby and not any(add & nearby for add, _ in outcomes):
            warn(f"Review alternative explanation for {region['channel']} deficit "
                 f"at {region['mass_range_GeV']} GeV", stacklevel=2)


def check_failure_review(answer, advice, observations, applied, candidates):
    """Keep scientific explanations separate from the edits actually applied by the program."""
    check_regions(advice, applied, candidates)
    supplied = answer.get("failure_review")
    reviews = {}
    for cause, issue in advice["issues"].items():
        item = supplied.get(cause) if isinstance(supplied, dict) else None
        if not isinstance(item, dict):
            warn(f"Missing failure_review for {cause}", stacklevel=2)
            item = {"reason": item}
        files = cited_files(item.get("files"), observations)
        review = {"files": files, "reason": description(item, "reason", f"failure_review.{cause}")}
        suggested = set(issue["edits"])
        if suggested and not any(suggested <= set(changes) for changes in applied):
            review["revision_reason"] = description(item, "revision_reason", f"failure_review.{cause}")
        elif item.get("revision_reason"):
            review["revision_reason"] = description(item, "revision_reason")
        reviews[cause] = review
    return reviews

