"""Read projection evidence and apply the workflow's single-fit acceptance criteria."""

from warnings import warn

from read_fit_product import mass_plot
from reply_fields import choice, description, measurement, string_list

DIAGNOSTICS = ("overfitting", "underfitting", "pathological_interference", "nonconvergence")
SCAN_EFFECTS = ("significant", "not_significant", "uncertain")


def diagnostic(items, name):
    item = items.get(name) if isinstance(items, dict) else None
    if not isinstance(item, dict):
        raise ValueError(f"diagnostics.{name} needs status and evidence")
    status = choice(item.get("status"), ("present", "absent", "uncertain"), f"{name}.status")
    finding = {"status": status, "evidence": description(item, "evidence", name)}
    if name == "overfitting" and status != "absent":
        if isinstance(item.get("drop_control"), str):
            finding["drop_control"] = item["drop_control"].strip()
        if item.get("suspect_waves") and item.get("instability_evidence"):
            finding.update(suspect_waves=wave_names(item["suspect_waves"], "suspect_waves"),
                           instability_evidence=description(item, "instability_evidence"))
    return finding


def wave_names(value, field, fitted=None):
    try:
        names = string_list(value, field)
    except ValueError as exc:
        warn(str(exc), stacklevel=2)
        return []
    if fitted is not None and not set(names) <= fitted:
        warn(f"Ignoring unfitted wave names in {field}", stacklevel=2)
        return [n for n in names if n in fitted]
    return names


def sample_rows(value, field, width):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{field} needs three adjacent bins with four numbers per bin")
    rows = []
    for i, row in enumerate(value):
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError(f"{field}[{i}] needs four numbers")
        rows.append([measurement(v, f"{field}[{i}][{j}]") for j, v in enumerate(row)])
    if not 0 < rows[0][0] < rows[1][0] < rows[2][0]:
        raise ValueError(f"{field} needs increasing positive mass bin centers")
    if width is not None and any(abs(b[0] - a[0] - width) > width * 0.35
                                 for a, b in zip(rows[:-1], rows[1:], strict=True)):
        raise ValueError(f"{field}: adjacent centers must be about {width:g} GeV apart")
    return rows


def mass_bounds(value, field):
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError(f"{field} needs [low, high] in GeV")
    lo, hi = (measurement(x, field) for x in value)
    if not 0 < lo < hi:
        raise ValueError(f"{field} needs increasing, positive masses in GeV")
    return [lo, hi]


def mass_evidence(path, item, native, names, flags):
    primary = native or item
    source = "plot_arrays" if native else "image"
    width = None
    if not native and item.get("bin_width_GeV") is not None:
        width = measurement(item["bin_width_GeV"], f"{path}.bin_width_GeV")
        if width <= 0:
            raise ValueError(f"{path}.bin_width_GeV must be positive")
    label = f"{path}.samples"
    rows = sample_rows(primary["samples"], label, width) if primary.get("samples") is not None else None
    extras = [] if native else item.get("other_windows", [])
    if not isinstance(extras, list):
        warn(f"{path}: ignoring malformed additional windows", stacklevel=2)
        extras = []
    attributed = item.get("curve_partners", {})
    if not isinstance(attributed, dict):
        warn(f"{path}: ignoring malformed curve attribution", stacklevel=2)
        attributed = {}
    waves = wave_names(item.get("waves", []), f"{path}.waves", names)
    unresolved = rows is None
    regions = []
    screened = []
    windows = native["severe_windows"] if native else ([item] if rows is not None else []) + extras
    for i, win in enumerate(windows):
        try:
            if not isinstance(win, dict):
                raise ValueError(f"{path}: expected a mass window object")
            samples = rows if win is item else sample_rows(win.get("samples"), f"{path}.window[{i}].samples", width)
            if any(min(c, t) < 0 or d <= 0 for _, c, t, d in samples):
                raise ValueError(f"{path}: use populated bins and nonnegative curve heights")
            if not all(c >= 2 * max(t, d) for _, c, t, d in samples):
                continue
            window = {"samples": samples, "curve": win.get("curve"), "data_errors": None}
            screened.append(window)
            errors = win.get("data_errors")
            if errors is None:
                unresolved = True
                continue
            if not isinstance(errors, list) or len(errors) != 3:
                raise ValueError(f"{path}.data_errors needs three uncertainties or null")
            errors = [measurement(e, f"{path}.data_errors") for e in errors]
            window["data_errors"] = errors
            if any(e <= 0 for e in errors):
                unresolved = True
                continue
            if not all(c - max(t, d) >= 3 * e for (_, c, t, d), e in zip(samples, errors, strict=True)):
                continue
            # If the feature extent is unspecified, the observed three bins provide a lower bound.
            extent = [samples[0][0], samples[-1][0]]
            try:
                bounds = mass_bounds(win.get("mass_range_GeV") or extent, f"{path}.mass_range_GeV")
                if not bounds[0] <= extent[0] < extent[1] <= bounds[1]:
                    raise ValueError(f"{path}: range does not contain all sampled centers")
            except ValueError as exc:
                warn(f"{exc}. Using the sampled interval.", stacklevel=2)
                bounds = extent
            curve = win.get("curve")
            if not isinstance(curve, str) or not curve.strip():
                raise ValueError(f"{path}: identify the curve measured in this window (describe an unlabelled curve)")
            partners = attributed.get(curve, waves if curve == primary.get("curve") else win.get("waves", []))
            partners = wave_names(partners, f"{path}.curve_partners", names)
            corroborated = any(set(pair["waves"]) <= set(partners) for pair in flags)
            if corroborated or all(c >= 3 * max(t, d) for _, c, t, d in samples):
                regions.append({"file": path, "curve": curve, "mass_range_GeV": bounds, "waves": partners,
                                "samples": samples, "data_errors": errors, "signed_pair_support": corroborated, "source": source})
        except ValueError as exc:
            warn(f"Skipping unusable mass window: {exc}", stacklevel=2)
            unresolved = True
    deficit = primary.get("deficit_bins")
    try:
        deficit = sample_rows(deficit, f"{path}.deficit_bins", width) if deficit else []
    except ValueError as exc:
        warn(f"Skipping unusable deficit bins: {exc}", stacklevel=2)
        deficit = []
        unresolved = True
    if not native and (rows or deficit or extras) and width is None:
        warn(f"{path}: adjacent bin spacing could not be verified", stacklevel=2)
        unresolved = True
        regions = []
        deficit = []
    missing = bool(deficit) and all(err > 0 and d - t >= 2 * err for _, t, d, err in deficit)
    check = {**(native or {}), "waves": waves, "samples": rows, "deficit_bins": deficit, "source": source}
    if screened and not native:
        check["screened_windows"] = screened
    if width is not None:
        check["bin_width_GeV"] = width
    if isinstance(primary.get("curve"), str):
        check["curve"] = primary["curve"]
    if item.get("evidence"):
        check["evidence"] = description(item, "evidence", path)
    return check, regions, unresolved, missing


def dalitz_evidence(answer, fit, measured):
    path = next((f"{fit['id']}/figure/{n}" for n in fit["plots"] if n.rsplit(".", 1)[0].endswith("dalitz_pull")), None)
    if path is None:
        return {"file": None, "pattern": "unreadable", "regions": "No Dalitz pull plot available.",
                "comparison": "No pull-map comparison available.", "chi2": None, "nbins": None,
                "ratio": None, "missing_regions": []}
    item = answer.get("dalitz_check")
    if not isinstance(item, dict):
        raise ValueError(f"Give dalitz_check for {path}")
    if item.get("file", path) != path:
        warn(f"Using the sole supplied Dalitz pull plot {path} for this fit", stacklevel=2)
    pattern = choice(item.get("pattern"), ("structured", "isolated", "compatible", "unreadable"), "dalitz_check.pattern")
    native = measured.get(path, {})
    numbers = native or item
    chi2, bins = numbers.get("chi2"), numbers.get("nbins")
    if chi2 is not None:
        chi2 = measurement(chi2, "dalitz_check.chi2")
        if chi2 < 0:
            raise ValueError("dalitz_check.chi2 must be nonnegative")
    if bins is not None:
        bins = measurement(bins, "dalitz_check.nbins")
        if bins <= 0 or int(bins) != bins:
            raise ValueError("dalitz_check.nbins must be a positive integer")
        bins = int(bins)
    if not item.get("regions") and pattern in ("unreadable", "compatible"):
        observed = "Residuals unreadable." if pattern == "unreadable" else "No localized residual region reported."
    else:
        observed = description(item, "regions", "dalitz_check")
    regions = item.get("missing_regions", [])
    if not isinstance(regions, list):
        warn("Ignoring malformed Dalitz region list", stacklevel=2)
        regions = []
    missing = []
    for region in regions:
        if not isinstance(region, dict) or region.get("channel") not in ("kk", "kstp", "kstm"):
            warn("Skipping region without a physical channel", stacklevel=2)
            continue
        try:
            bounds = mass_bounds(region.get("mass_range_GeV"), "missing_regions.mass_range_GeV")
        except ValueError as exc:
            warn(f"Skipping unlocalized Dalitz region: {exc}", stacklevel=2)
            continue
        missing.append({"channel": region["channel"], "mass_range_GeV": bounds})
    return {**native, "file": path, "chi2": chi2, "nbins": bins, "ratio": chi2 / bins if chi2 is not None and bins else None,
            "pattern": pattern, "regions": observed, "missing_regions": missing,
            "comparison": description(item, "comparison") if item.get("comparison") else "No comparison supplied."}


def apply_diagnostics(report, fit, controls):
    """Apply the same evidence constraints after the initial read and the matched comparison."""
    findings = {k: dict(v) for k, v in report["diagnostics"].items()}
    dalitz = report["dalitz_check"]
    ratio, pattern = dalitz["ratio"], dalitz["pattern"]
    under = findings["underfitting"]
    if report["deficits"] or (ratio is not None and ratio >= 2 and pattern == "structured"):
        under.update(status="present", evidence=f"Mass deficit files: {[v['file'] for v in report['deficits']]}; "
                     f"Dalitz {dalitz['chi2']}/{dalitz['nbins']}, {pattern}: {dalitz['regions']}")
    elif under["status"] == "absent" and (ratio is None or pattern == "unreadable" or ratio >= 4):
        under.update(status="uncertain", evidence=f"Dalitz {dalitz['chi2']}/{dalitz['nbins']}, {pattern}: {dalitz['regions']}")
    over = findings["overfitting"]
    if over["status"] != "absent":
        control = controls.get(over.get("drop_control"))
        names = {w for group in fit["states"].values() for w in group}
        suspects = over.get("suspect_waves", [])
        if not (control and control["credible_removal"]):
            if (suspects and set(suspects) <= names and over.get("instability_evidence")) or (over["status"] == "uncertain" and control):
                over["status"] = "uncertain"
            else:
                findings["overfitting"] = {"status": "absent", "evidence": "Redundancy unestablished by a matched removal."}
    passed = fit["success"] and report["broad_agreement"] and all(d["status"] == "absent" for d in findings.values())
    return {**report, "diagnostics": findings, "passed": passed}


def measurement_assessment(answer, fit, measured, controls, cvg_thr):
    broad = answer.get("broad_agreement")
    if isinstance(broad, str):
        broad = choice(broad, ("true", "false"), "broad_agreement") == "true"
    if type(broad) is not bool:
        raise ValueError("broad_agreement must be a JSON boolean")
    expected = {f"{fit['id']}/figure/{n}" for n in fit["plots"] if mass_plot(n)}
    checks = answer.get("mass_checks", {})
    if not isinstance(checks, dict):
        checks = {}
    if set(checks) - expected:
        warn("Ignoring mass checks for unrecognized paths", stacklevel=2)
    if missing := expected - (checks.keys() | measured.keys()):
        raise ValueError(f"Missing mass readings for {sorted(missing)}. Use samples: null if unreadable.")
    effective, interference, deficits = {}, [], []
    unresolved = not expected or bool(fit.get("missing_mass_plots"))
    names = {w for group in fit["states"].values() for w in group}
    flags = (fit.get("fractions") or {}).get("cancellation_flags", [])
    for path in sorted(expected):
        item = checks.get(path, {})
        if not isinstance(item, dict):
            warn(f"{path}: ignoring malformed curve description", stacklevel=2)
            item = {}
        try:
            check, found, unknown, deficient = mass_evidence(path, item, measured.get(path), names, flags)
        except ValueError as exc:
            # A questionable window cannot establish or exclude interference.
            warn(f"Unusable mass readings for {path}: {exc}", stacklevel=2)
            check, found, unknown, deficient = {"source": "unreadable", "error": str(exc)}, [], True, False
        effective[path] = check
        interference.extend(found)
        unresolved |= unknown
        if deficient:
            deficits.append({"file": path, "samples": check["deficit_bins"]})
    items = answer.get("diagnostics")
    findings = {k: diagnostic(items, k) for k in ("underfitting", "overfitting")}
    findings["pathological_interference"] = {
        "status": "present" if interference else "uncertain" if unresolved else "absent",
        "evidence": "Three-bin comparisons and signed partner support in mass_checks and interference."}
    if cvg_thr > 0:
        findings["nonconvergence"] = {"status": fit["random_starts"]["nonconvergence"],
                                      "evidence": f"Failed starts {fit['random_starts']['failed']}; threshold {cvg_thr:g}."}
    else:
        findings["nonconvergence"] = diagnostic(items, "nonconvergence")
    dalitz = dalitz_evidence(answer, fit, measured)
    files = {f"{fit['id']}/figure/{n}" for n in fit["plots"]}
    mismatches = []
    if not broad and fit["success"] and files:
        evidence = answer.get("coherent_mismatches")
        if evidence is None or evidence == []:
            evidence = [{"file": v["file"], "kind": "mass_total", "data_minus_fit": v["samples"]} for v in deficits]
            if dalitz["pattern"] == "structured" and dalitz["ratio"] is not None and dalitz["ratio"] >= 2:
                evidence.append({"file": dalitz["file"], "kind": "dalitz_residual", "data_minus_fit": dalitz["regions"]})
        if not isinstance(evidence, list) or not evidence:
            warn("Missing coherent_mismatches for failed broad agreement", stacklevel=2)
            evidence = []
        for v in evidence:
            if (not isinstance(v, dict) or not isinstance(v.get("file"), str) or v["file"] not in files
                    or v.get("kind") not in ("mass_total", "angular_total", "dalitz_residual")):
                warn("Ignoring mismatch with unknown file or kind", stacklevel=2)
                continue
            mismatches.append({"file": v["file"], "kind": v["kind"], "data_minus_fit": description(v, "data_minus_fit")})
    report = {"summary": description(answer, "summary"), "diagnostics": findings, "broad_agreement": broad,
              "coherent_mismatches": mismatches, "mass_checks": effective, "dalitz_check": dalitz,
              "interference": interference, "deficits": deficits}
    return apply_diagnostics(report, fit, controls)


def combine_measurements(measurements):
    severity = ("absent", "uncertain", "present")
    findings = {key: max((v["diagnostics"][key] for v in measurements.values()),
                         key=lambda f: severity.index(f["status"])) for key in DIAGNOSTICS}
    regions = [i for v in measurements.values() for i in v["interference"]]
    passed = all(v["passed"] for v in measurements.values())
    return {"diagnostics": findings, "baseline_single_passed": passed, "passed": passed,
            "broad_agreement": all(v["broad_agreement"] for v in measurements.values()),
            "projection_checks": measurements, "interference_regions": regions,
            "interference_waves": sorted({w for i in regions for w in i["waves"]}),
            "interference_files": list(dict.fromkeys(i["file"] for i in regions))}



