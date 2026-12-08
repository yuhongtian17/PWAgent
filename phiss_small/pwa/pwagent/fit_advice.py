"""Validate fit-specific recommendations and reattach the requested fit products."""

import numpy as np

from read_fit_product import GROUPS, mass_plot, original_plot, plot_paths, read_trials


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


def validate_advice(result, sources, baseline, catalog, records=None):
    if result["passed"]:
        result.pop("next_fit", None)
        return
    causes = {k for k, item in result["diagnostics"].items() if item["status"] != "absent"}
    if not causes and not result["baseline_single_passed"]:
        causes.add("baseline_fit")
    if result.get("uncertain_combos") or any(any(s.values()) for s in result.get("required_edits", {}).values()):
        causes.add("scan")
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
        cited = cited_files(issue.get("files"), sources)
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
                    paths.extend(f"{source}/{n}" for n in ("fit_frac.csv", "fit_frac_err.csv"))
                cited.extend(f for f in paths if f in sources)
        files.extend(cited)
        effective_issues[cause] = {**issue, "files": list(dict.fromkeys(cited))}
    result["next_fit"] = {"issues": effective_issues, "files": list(dict.fromkeys(files))}


def reread_advice(journal, row, advice, cvg_thr):
    prev = journal.rounds[row["rd"] - 1]
    sources = fit_sources(journal.pwa, prev["directory"], prev["fits"])
    documents, images = {}, []
    for name in advice["files"]:
        if name not in sources:
            raise ValueError(f"Recommended fit product is no longer available: {name}")
        path = sources[name]
        if path.parent.name == "figure":
            images.extend(original_plot(path, name))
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
        elif path.name == "error_matrix.npy":
            try:
                matrix = np.load(path, allow_pickle=False)
                documents[name] = {"shape": list(matrix.shape),
                                   "entries": np.where(np.isfinite(matrix), matrix, None).tolist()}
            except (ValueError, TypeError, EOFError) as exc:
                documents[name] = {"read_error": str(exc)}
        else:
            documents[name] = path.read_text(encoding="utf-8-sig")
    return {"next_fit": advice, "reread_files": documents}, images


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
        if not actions and not (allow_unchanged and set() in differences):
            raise ValueError(f"Identify the actual amplitude-model change addressing {cause}")
        if not any(actions <= diff for diff in differences):
            raise ValueError(f"The edits cited for {cause} must occur together in an actual chosen or tested model")
        if actions != wave_edits(issue["edits"]):
            revision = review.get("revision_reason")
            if not isinstance(revision, str) or not revision.strip():
                raise ValueError(f"Explain why the evidence favors the alternative to the initial suggestion for {cause}")

