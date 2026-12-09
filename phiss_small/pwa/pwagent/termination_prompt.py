"""Acceptance criteria for the current fitted model."""

import math

from read_fit_product import mass_plot

DIAGNOSTICS = ("overfitting", "underfitting", "pathological_interference", "nonconvergence")
SCAN_EFFECTS = ("significant", "not_significant", "uncertain")

# 分别评估同一谱区的相消、缺失和冗余，所有有效判定以实测投影为依据。
def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def text_field(item, key):
    value = item.get(key) if isinstance(item, dict) else None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Explain {key}")
    return value


def sample_rows(value, columns, width=None):
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError("Supply three adjacent populated bins")
    for row in value:
        if not isinstance(row, list) or len(row) != columns or not all(finite(x) for x in row):
            raise ValueError("Each bin needs finite numerical coordinates and heights")
    if not 0 < value[0][0] < value[1][0] < value[2][0]:
        raise ValueError("List consecutive bin centers in increasing mass order")
    if width is not None and (not finite(width) or width <= 0 or
                              any(abs(b[0] - a[0] - width) > width * 0.35
                                  for a, b in zip(value[:-1], value[1:], strict=True))):
        raise ValueError("The three centers must be one plotted bin width apart")
    return value


def mass_regions(path, item, native, names, flags):
    """Check each curve in its own region against the same three data and total bins."""
    waves = item.get("waves")
    width = None if native else item.get("bin_width_GeV")
    primary = native or item
    rows = primary.get("samples")
    extra = item.get("other_windows", [])
    attributed = item.get("curve_partners", {})
    if not isinstance(extra, list) or not isinstance(attributed, dict):
        raise ValueError("Use a list for other_windows and a curve-to-wave list mapping for curve_partners")
    if not native and (rows is not None or extra or item.get("deficit_bins")) and (not finite(width) or width <= 0):
        raise ValueError(f"Read the plotted bin width for {path}")
    if not isinstance(waves, list) or not all(isinstance(w, str) and w in names for w in waves):
        raise ValueError("Identify fitted partner waves or [] if unlabelled")
    if rows is not None:
        sample_rows(rows, 4, width)
    unresolved = rows is None
    windows = native["severe_windows"] if native else ([item] if rows is not None else []) + extra
    regions = []
    for win in windows:
        if not isinstance(win, dict):
            raise ValueError(f"Invalid local window for {path}")
        samples = sample_rows(win.get("samples"), 4, width)
        if any(min(c, t) < 0 or d <= 0 for _, c, t, d in samples):
            raise ValueError("Read populated data bins and nonnegative heights")
        if not all(c >= 2 * max(t, d) for _, c, t, d in samples):
            continue
        bounds = win.get("mass_range_GeV")
        if (not isinstance(bounds, list) or len(bounds) != 2 or not all(finite(x) for x in bounds)
                or not 0 < bounds[0] <= samples[0][0] < samples[-1][0] <= bounds[1]):
            raise ValueError(f"Give the local range containing all three centers for {path}")
        errors = win.get("data_errors")
        if not isinstance(errors, list) or len(errors) != 3 or not all(finite(e) and e > 0 for e in errors):
            unresolved = True
            continue
        if not all(c - max(t, d) >= 3 * e for (_, c, t, d), e in zip(samples, errors, strict=True)):
            continue
        curve = text_field(win, "curve")
        partners = attributed.get(curve, waves if curve == primary.get("curve") else win.get("waves", []))
        if not isinstance(partners, list) or not all(isinstance(w, str) and w in names for w in partners):
            raise ValueError(f"Use fitted wave names for {curve}")
        corroborated = any(set(pair["waves"]) <= set(partners) for pair in flags)
        if corroborated or all(c >= 3 * max(t, d) for _, c, t, d in samples):
            regions.append({"file": path, "curve": curve, "mass_range_GeV": bounds, "waves": partners,
                            "samples": samples, "data_errors": errors, "signed_pair_support": corroborated,
                            "source": "plot_arrays" if native else "image"})
    return rows, regions, unresolved


def measurement_assessment(answer, fit, measured, controls, cvg_thr):
    """Evaluate a single measurement before deciding which wave, if any, to change."""
    text_field(answer, "summary")
    ident = fit["id"]
    checks = answer.get("mass_checks")
    expected = {f"{ident}/figure/{n}" for n in fit["plots"] if mass_plot(n)}
    if not isinstance(checks, dict) or set(checks) != expected:
        raise ValueError(f"Return mass_checks for exactly {sorted(expected)}")
    findings = answer.get("diagnostics")
    if not isinstance(findings, dict) or set(findings) != set(DIAGNOSTICS):
        raise ValueError(f"Assess exactly {DIAGNOSTICS}")
    findings = {k: dict(v) for k, v in findings.items() if isinstance(v, dict)}
    if len(findings) != len(DIAGNOSTICS):
        raise ValueError("Provide a diagnostic object for every finding")
    for finding in findings.values():
        text_field(finding, "evidence")
        if finding.get("status") not in ("present", "absent", "uncertain"):
            raise ValueError("Invalid diagnostic status")
    if type(answer.get("broad_agreement")) is not bool:
        raise ValueError("broad_agreement must be boolean")
    if not answer["broad_agreement"] and fit["success"] and fit["plots"]:
        evidence = answer.get("coherent_mismatches")
        files = {f"{ident}/figure/{n}" for n in fit["plots"]}
        if not isinstance(evidence, list) or not evidence:
            raise ValueError("A failed broad_agreement needs a coherent total-versus-data discrepancy")
        for mismatch in evidence:
            if (not isinstance(mismatch, dict) or mismatch.get("file") not in files or mismatch.get("kind")
                    not in ("mass_total", "angular_total", "dalitz_residual")):
                raise ValueError("Cite an actual mass, angular or Dalitz discrepancy for this measurement")
            text_field(mismatch, "data_minus_fit")
    unresolved = not expected or bool(fit.get("missing_mass_plots"))
    interference, deficits, effective_checks = [], [], {}
    flags = (fit.get("fractions") or {}).get("cancellation_flags", [])
    names = {w for group in fit["states"].values() for w in group}
    for path, item in checks.items():
        text_field(item, "evidence")
        native = measured.get(path)
        rows, regions, missing = mass_regions(path, item, native, names, flags)
        interference.extend(regions)
        unresolved |= missing
        deficit = native["deficit_bins"] if native else item.get("deficit_bins", [])
        if deficit:
            deficit = sample_rows(deficit, 4, None if native else item.get("bin_width_GeV"))
            if all(err > 0 and d - t >= 2 * err for _, t, d, err in deficit):
                deficits.append({"file": path, "samples": deficit})
        effective_checks[path] = {**item, **(native or {}), "samples": rows, "deficit_bins": deficit,
                                  "source": "plot_arrays" if native else "image"}
    status = "present" if interference else "uncertain" if unresolved else "absent"
    findings["pathological_interference"] = {"status": status, "evidence":
        "See three-bin comparisons and their source in projection_checks; signed fractions identify possible partners."}
    dalitz = answer.get("dalitz_check")
    paths = [f"{ident}/figure/{n}" for n in fit["plots"] if n.rsplit(".", 1)[0].endswith("dalitz_pull")]
    if not isinstance(dalitz, dict) or dalitz.get("file") != next(iter(paths), None):
        raise ValueError(f"Identify the Dalitz pull plot {paths or [None]}")
    for key in ("regions", "comparison"):
        text_field(dalitz, key)
    pattern = dalitz.get("pattern")
    if pattern not in ("structured", "isolated", "compatible", "unreadable"):
        raise ValueError("Classify the Dalitz residual pattern")
    numbers = measured.get(dalitz["file"], dalitz)
    chi2, bins = numbers.get("chi2"), numbers.get("nbins")
    if chi2 is None and bins is None and (not paths or pattern == "unreadable"):
        ratio = None
    elif finite(chi2) and chi2 >= 0 and type(bins) is int and bins > 0 and paths:
        ratio = chi2 / bins
    else:
        raise ValueError("Read the chi2 numerator and positive integer bin count separately")
    dalitz = {**dalitz, **numbers, "chi2": chi2, "nbins": bins, "ratio": ratio}
    regions = dalitz.get("missing_regions")
    if not isinstance(regions, list):
        raise ValueError("Give missing_regions as a list; use [] for an unlocalized deficit")
    for region in regions:
        bounds = region.get("mass_range_GeV") if isinstance(region, dict) else None
        if (not isinstance(bounds, list) or len(bounds) != 2 or not all(finite(x) for x in bounds)
                or not 0 < bounds[0] < bounds[1] or region.get("channel") not in ("kk", "kstp", "kstm")):
            raise ValueError("A missing region needs a physical channel and increasing mass bounds in GeV")
    under = findings["underfitting"]
    if deficits or (ratio is not None and ratio >= 2 and pattern == "structured"):
        under.update(status="present", evidence=f"Mass deficit files: {[v['file'] for v in deficits]}; "
                     f"Dalitz {chi2}/{bins}, {pattern}: {dalitz['regions']}")
    elif under["status"] == "absent" and (ratio is None or pattern == "unreadable" or ratio >= 4):
        under.update(status="uncertain", evidence=f"Dalitz {chi2}/{bins}, {pattern}: {dalitz['regions']}")
    # A claimed redundant wave needs an independently fitted, non-worse removal.
    over = findings["overfitting"]
    if over["status"] != "absent":
        source = over.get("drop_control")
        control = controls.get(source) if isinstance(source, str) else None
        suspects = over.get("suspect_waves")
        local_suspicion = (isinstance(suspects, list) and bool(suspects) and all(
            isinstance(w, str) and w in names for w in suspects)
            and isinstance(over.get("instability_evidence"), str) and bool(over["instability_evidence"].strip()))
        if not (control and control["credible_removal"]):
            if local_suspicion or (over["status"] == "uncertain" and control):
                over["status"] = "uncertain"
            else:
                findings["overfitting"] = {"status": "absent", "evidence": "Redundancy unestablished by a matched removal."}
    if cvg_thr > 0:
        findings["nonconvergence"] = {"status": fit["random_starts"]["nonconvergence"],
                                      "evidence": f"Failed starts {fit['random_starts']['failed']}; threshold {cvg_thr:g}."}
    passed = (fit["success"] and answer["broad_agreement"] and
              all(d["status"] == "absent" for d in findings.values()))
    return {"summary": answer["summary"], "diagnostics": findings, "broad_agreement": answer["broad_agreement"],
            "coherent_mismatches": answer.get("coherent_mismatches", []),
            "passed": passed, "mass_checks": effective_checks, "dalitz_check": dalitz, "interference": interference,
            "deficits": deficits}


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



