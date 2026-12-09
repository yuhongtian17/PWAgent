"""Validate fit-specific recommendations and reattach the requested fit products."""

import numpy as np

from analyze_api import ask, audit_file
from generate_fix_prompt import READ_FILES
from read_fit_product import GROUPS, embedded_measurement, mass_plot, original_plot, plot_paths, read_trials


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


def wave_edits(items):
    if not isinstance(items, list):
        raise ValueError("Provide edits as a list of {operation, wave} objects")
    edits = set()
    for item in items:
        if (not isinstance(item, dict) or item.get("operation") not in ("add", "drop")
                or not isinstance(item.get("wave"), str)):
            raise ValueError("Each model edit needs add or drop and an exact wave name")
        edits.add((item["operation"], item["wave"]))
    return edits


def cited_files(files, available):
    if not isinstance(files, list) or not files or not all(isinstance(f, str) and f in available for f in files):
        raise ValueError("Cite one or more exact available evidence paths")
    return list(dict.fromkeys(files))


def failure_causes(result):
    if result["passed"]:
        return set()
    causes = {k for k, item in result["diagnostics"].items() if item["status"] != "absent"}
    if not causes and not result["baseline_single_passed"]:
        causes.add("baseline_fit")
    if result.get("uncertain_combos") or any(any(s.values()) for s in result.get("required_edits", {}).values()):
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


def check_partner_removal(edits, zones):
    dropped = {w for op, w in edits if op == "drop"}
    partners = {w for zone in zones for w in zone["partners"]}
    if not dropped or (partners and partners.isdisjoint(dropped)):
        raise ValueError(f"Remove or replace a partner of the confirmed cancellation; identified partners: {sorted(partners)}")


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


def check_deficit_test(issue, edits, regions):
    additions = {w for op, w in edits if op == "add"}
    uncovered = [r for r in regions if additions.isdisjoint(r["nearby_catalog_waves"])]
    if uncovered:
        reason = issue.get("alternative_test")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"Address the distinct deficit regions {uncovered} with a localized test, "
                             "or explain in alternative_test how the actual changes affect missing strength there")


def check_local_edits(edits, zones):
    for zone in zones:
        local = set(zone["members"])
        additions = {w for op, w in edits if op == "add" and w in local}
        removals = {w for op, w in edits if op == "drop" and w in local}
        if len(additions) > len(removals):
            raise ValueError(f"Do not stack additional waves in the cancelling region {zone}. "
                             "Use a targeted removal or replacement there; address deficits elsewhere.")


def validate_advice(result, sources, baseline, catalog, records=None):
    causes = failure_causes(result)
    if not causes:
        result.pop("next_fit", None)
        return
    advice = result.get("next_fit")
    issues = advice.get("issues") if isinstance(advice, dict) else None
    if not isinstance(issues, dict) or set(issues) != causes:
        raise ValueError(f"Give next_fit.issues for exactly the effective failure causes {sorted(causes)}")
    current = {w for g in GROUPS for w in baseline[g]}
    available = {w for g in GROUPS for w in catalog[g]}
    files = []
    effective_issues = {}
    for cause, issue in issues.items():
        if not isinstance(issue, dict) or not isinstance(issue.get("reason"), str) or not issue["reason"].strip():
            raise ValueError(f"Explain wave attribution and the suggested test for {cause}")
        waves = issue.get("waves")
        if not isinstance(waves, list) or not waves or not all(isinstance(w, str) and w in available for w in waves):
            raise ValueError(f"Identify fitted or candidate waves to test for {cause}; label a tentative attribution")
        suggested = wave_edits(issue.get("edits"))
        if not suggested or any(w not in waves or (w in current) != (op == "drop") for op, w in suggested):
            raise ValueError(f"Suggest applicable model edits involving the named waves for {cause}")
        if cause == "pathological_interference" and result["diagnostics"][cause]["status"] == "present":
            check_partner_removal(suggested, result["cancellation_zones"])
            check_local_edits(suggested, result["cancellation_zones"])
        if cause == "underfitting":
            check_deficit_test(issue, suggested, result["independent_deficits"])
        cited = cited_files(issue.get("files"), sources)
        if cause in ("underfitting", "overfitting"):
            for report in result["projection_checks"].values():
                cited.extend(d["file"] for d in report["deficits"] if d["file"] in sources)
                if report["dalitz_check"]["file"] in sources:
                    cited.append(report["dalitz_check"]["file"])
        related = set(waves)
        if cause == "pathological_interference":
            related.update(result["interference_waves"])
            cited.extend(f for f in result["interference_files"] if f in sources)
        for ident, fit in (records or {}).items():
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
            raise ValueError(f"Recommended fit product is no longer available: {name}")
        ident = name.split("/figure/")[0] if "/figure/" in name else name.rsplit("/", 1)[0]
        owners.setdefault(ident, []).append(name)
    for ident, files in owners.items():
        issues = {k: {"waves": v["waves"], "reason": v["reason"]} for k, v in advice["issues"].items()
                  if set(files).intersection(v["files"])}
        for offset in range(0, len(files), 3):
            names = files[offset:offset + 3]
            documents, images = read_sources(names, sources, args.cvg_thr)
            context = {"measurement": ident, "files": names, "documents": documents, "issues": issues}
            path = audit_file(journal.pwa, f"parts/reread.{ident.replace('/', '.')}.{offset}.json")

            def validate(answer, names=names):
                observations = answer.get("observations")
                if (not isinstance(observations, dict) or set(observations) != set(names)
                        or not all(isinstance(v, str) and v.strip() for v in observations.values())):
                    raise ValueError(f"Give one observation for every path in {names}")
                return observations

            findings.update(ask(args, path, journal.data["run_id"], row["rd"], "reread", READ_FILES,
                                context, images, validate, independent_part=True))
    return {"next_fit": advice, "reread_observations": findings}


def read_sources(names, sources, cvg_thr):
    documents, images = {}, []
    for name in names:
        path = sources[name]
        if path.parent.name == "figure":
            images.extend(original_plot(path, name))
            if mass_plot(path.name) or path.stem.endswith("dalitz_pull"):
                measured = embedded_measurement(path)
                if measured is not None:
                    documents[name] = measured
        elif path.name == "fit.log":
            starts, _ = read_trials(path.parent, include_starts=True, cvg_thr=cvg_thr)
            size = path.stat().st_size
            documents[name] = {"random_starts": starts, "size_bytes": size}
            with path.open("rb") as stream:
                if size <= 16384:
                    documents[name]["text"] = stream.read().decode("utf-8", errors="replace")
                else:
                    documents[name]["first_8_KiB"] = stream.read(8192).decode("utf-8", errors="replace")
                    stream.seek(-8192, 2)
                    documents[name]["last_8_KiB"] = stream.read().decode("utf-8", errors="replace")
        elif path.name.startswith("error_matrix."):
            try:
                matrix = np.load(path, allow_pickle=False) if path.suffix == ".npy" else np.loadtxt(path, ndmin=2)
                if matrix.size <= 400:
                    documents[name] = {"shape": list(matrix.shape),
                                       "entries": np.where(np.isfinite(matrix), matrix, None).tolist()}
                else:
                    diag = matrix.diagonal()
                    pairs = np.triu_indices_from(matrix, 1)
                    scale = np.sqrt(np.maximum(diag, 0))
                    denom = scale[pairs[0]] * scale[pairs[1]]
                    corr = np.divide(matrix[pairs], denom, out=np.zeros_like(denom), where=denom > 0)
                    indices = np.argsort(np.where(np.isfinite(corr), abs(corr), 0))[-12:][::-1]
                    documents[name] = {"shape": list(matrix.shape), "all_finite": bool(np.isfinite(matrix).all()),
                                       "largest_correlations": [[int(pairs[0][i]), int(pairs[1][i]), float(corr[i])]
                                                                for i in indices if np.isfinite(corr[i])]}
            except (ValueError, TypeError, EOFError) as exc:
                documents[name] = {"read_error": str(exc)}
        else:
            documents[name] = path.read_text(encoding="utf-8-sig")
    return documents, images


def check_failure_review(answer, advice, baseline, models, *, allow_unchanged=False):
    """Tie each reviewed cause to the evidence and the model actually chosen or tested."""
    findings = answer.get("evidence_used")
    if (not isinstance(findings, dict) or set(findings) != set(advice["files"])
            or not all(isinstance(v, str) and v.strip() for v in findings.values())):
        raise ValueError("Report one concrete observation for each reread file in evidence_used")
    reviews = answer.get("failure_review")
    if not isinstance(reviews, dict) or set(reviews) != set(advice["issues"]):
        raise ValueError(f"Review each failure cause in failure_review: {sorted(advice['issues'])}")
    before = {w for names in baseline.values() for w in names}
    differences = []
    for states in models:
        after = {w for names in states.values() for w in names}
        differences.append({("add", w) for w in after - before} | {("drop", w) for w in before - after})
    for cause, issue in advice["issues"].items():
        review = reviews[cause]
        if not isinstance(review, dict) or not isinstance(review.get("reason"), str) or not review["reason"].strip():
            raise ValueError(f"Explain the decision on the proposed remedy for {cause}")
        cited = cited_files(review.get("files"), advice["files"])
        if not set(cited).intersection(issue["files"]):
            raise ValueError(f"Cite reread evidence for {cause}")
        actions = wave_edits(review.get("edits"))
        if cause == "underfitting" and not allow_unchanged:
            check_deficit_test(review, actions, advice["independent_deficits"])
        if cause == "pathological_interference" and advice.get("cancellation_zones") and not allow_unchanged:
            # The source review may justify a different attribution from the analyst's first one.
            if not review.get("revision_reason"):
                check_partner_removal(actions, advice["cancellation_zones"])
            elif not any(op == "drop" for op, _ in actions):
                raise ValueError("Identify the partner removed or replaced after rereading the spectrum")
            check_local_edits(actions, advice["cancellation_zones"])
        if not actions and not (allow_unchanged and set() in differences):
            raise ValueError(f"Identify the actual amplitude-model change addressing {cause}")
        if not any(actions <= diff for diff in differences):
            raise ValueError(f"The edits cited for {cause} must occur together in an actual chosen or tested model")
        if actions != wave_edits(issue["edits"]):
            revision = review.get("revision_reason")
            if not isinstance(revision, str) or not revision.strip():
                raise ValueError(f"Explain why the evidence favors the alternative to the initial suggestion for {cause}")
    if advice["cancellation_zones"] and not allow_unchanged:
        repairs = wave_edits(reviews["pathological_interference"]["edits"])
        if advice["independent_deficits"]:
            repairs |= wave_edits(reviews["underfitting"]["edits"])
        for diff in differences:
            if repairs <= diff:
                try:
                    check_local_edits(diff, advice["cancellation_zones"])
                except ValueError:
                    continue
                return
        raise ValueError("Include an actual model that jointly tests the localized repairs without stacking "
                         "poles in the cancelling region")

