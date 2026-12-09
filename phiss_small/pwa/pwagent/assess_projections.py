"""Independent projection reads and matched one-wave decisions, assembled by exact fit ID."""

from pathlib import Path

from analyze_api import ask, audit_file
from generate_fix_prompt import COMPARE, EFFECT, MEASUREMENT
from read_fit_product import GROUPS, mass_plot, original_plot, plot_paths, projection_inputs, state_edits
from termination_prompt import SCAN_EFFECTS, measurement_assessment, text_field


def ratio_of(fit):
    return (fit.get("dalitz_check") or {}).get("ratio")


def comparison_controls(fit, pool):
    controls = {}
    for ident, other in pool.items():
        if ident == fit["id"] or not (fit["success"] and other["success"]):
            continue
        # Scan evidence is paired only within a batch and always involves its baseline.
        if "operation" in fit and (ident.rsplit("/", 1)[0] != fit["id"].rsplit("/", 1)[0]
                                   or "baseline" not in (fit["operation"], other["operation"])):
            continue
        edits = state_edits(fit["states"], other["states"])
        counts = {op: sum(len(groups[g]) for g in ("kk", "kstp")) if groups else 0
                  for op, groups in edits.items()}
        if not any(counts.values()):
            continue
        delta = other["aic"] - fit["aic"]
        ratio, other_ratio = ratio_of(fit), ratio_of(other)
        bins = (fit.get("dalitz_check") or {}).get("nbins")
        other_bins = (other.get("dalitz_check") or {}).get("nbins")
        compatible = (other_ratio is not None and ratio is not None and bins and bins == other_bins
                      and other_ratio <= ratio + (2 / bins) ** 0.5)
        same_deficit = (fit.get("projection_statuses", {}).get("underfitting") == "present"
                        and other.get("projection_statuses", {}).get("underfitting") == "present"
                        and all(s == "absent" for k, s in other["projection_statuses"].items() if k != "underfitting"))
        controls[ident] = {"edits": edits, "delta_aic": delta, "delta_nll": other["nll"] - fit["nll"],
                           "dalitz": other.get("dalitz_check"), "single_pass": other.get("single_pass"),
                           "credible_removal": bool(counts == {"add": 0, "drop": 1} and delta <= 0 and compatible
                                                    and (other.get("single_pass") is True or same_deficit)),
                           "one_edit": max(counts.values()) == 1}
    return controls


def short_report(report):
    return {k: report[k] for k in ("passed", "summary", "diagnostics", "dalitz_check", "interference", "deficits",
                                   "coherent_mismatches")}


def projection_assessments(journal, row, args, records, history):
    rd = row["rd"]
    reads, measured_by_id, initial = {}, {}, {}
    for ident, fit in records.items():
        images, measured = projection_inputs(journal.pwa / ident, ident)
        measured_by_id[ident] = measured
        dalitz_path = next((f"{ident}/figure/{n}" for n in fit["plots"]
                            if Path(n).stem.endswith("dalitz_pull")), None)
        native = measured.get(dalitz_path)
        if native and native["nbins"] > 0:
            fit["dalitz_check"] = {**native, "ratio": native["chi2"] / native["nbins"]}
        controls = comparison_controls(fit, history)
        mass_paths = [f"{ident}/figure/{n}" for n in fit["plots"] if mass_plot(n)]
        context = {"round": rd, "mode": row["mode"], "fit": fit, "mass_paths": mass_paths,
                   "dalitz_path": dalitz_path, "plot_measurements": measured, "cvg_thr": args.cvg_thr,
                   "comparisons": controls}
        # Legacy prior outputs may only have a printed Dalitz title. Supply the
        # immediate predecessor so that its residual map can be compared directly.
        if history:
            prior = next(reversed(history))
            for path in plot_paths(journal.pwa / prior):
                if path.stem.endswith("dalitz_pull"):
                    images.extend(original_plot(path, f"previous comparison: {prior}/figure/{path.name}"))
                    break
        path = audit_file(journal.pwa, f"parts/{ident.replace('/', '.')}.projection.json")

        def validate(answer, fit=fit, measured=measured, controls=controls):
            measurement_assessment(answer, fit, measured, controls, args.cvg_thr)
            return answer

        reads[ident] = ask(args, path, journal.data["run_id"], rd, "projection", MEASUREMENT, context, images,
                           validate, independent_part=True)
        result = measurement_assessment(reads[ident], fit, measured, controls, args.cvg_thr)
        fit["dalitz_check"] = result["dalitz_check"]
        initial[ident] = result
    # Resolve matched controls after all titles and residuals have been read:
    # neither the baseline nor an early candidate depends on traversal order.
    for ident, fit in records.items():
        fit["single_pass"] = initial[ident]["passed"]
        fit["projection_statuses"] = {k: v["status"] for k, v in initial[ident]["diagnostics"].items()}
    reports = {}
    for ident, fit in records.items():
        controls = comparison_controls(fit, history or records)
        answer = reads[ident]
        if controls:
            for k, control in controls.items():
                if k in initial:
                    control["projection_summary"] = initial[k]["summary"]
            context = {"fit": ident, "current": short_report(initial[ident]), "matched_controls": controls}
            path = audit_file(journal.pwa, f"parts/{ident.replace('/', '.')}.comparison.json")

            def verify(reply, controls=controls):
                for key in ("overfitting", "underfitting"):
                    finding = reply.get(key)
                    text_field(finding, "evidence")
                    if finding.get("status") not in ("present", "absent", "uncertain"):
                        raise ValueError(f"Classify {key}")
                text_field(reply, "comparison")
                over = reply["overfitting"]
                if over["status"] == "present" and not controls.get(str(over.get("drop_control")), {}).get("credible_removal"):
                    raise ValueError("Confirmed redundancy needs a credible matched single removal")
                return reply

            compared = ask(args, path, journal.data["run_id"], rd, "comparison", COMPARE, context, [],
                           verify, independent_part=True)
            answer = {**answer, "diagnostics": {**answer["diagnostics"],
                      **{k: compared[k] for k in ("overfitting", "underfitting")}},
                      "dalitz_check": {**answer["dalitz_check"], "comparison": compared["comparison"]}}
        report = measurement_assessment(answer, fit, measured_by_id[ident], controls, args.cvg_thr)
        before = ratio_of(fit)
        improving = [k for k, c in controls.items() if c["one_edit"] and c["edits"]["add"]
                     and before is not None and before >= 2
                     and c["dalitz"] and c["dalitz"].get("ratio") is not None and c["dalitz"]["ratio"] < before * 0.65
                     and c["delta_aic"] < 0]
        if improving and report["diagnostics"]["underfitting"]["status"] == "absent":
            report["diagnostics"]["underfitting"] = {
                "status": "present" if report["dalitz_check"]["pattern"] == "structured" else "uncertain",
                "evidence": f"Elevated Dalitz residuals and improved matched amplitude models: {improving}"}
            report["passed"] = False
        reports[ident] = report
    for ident, report in reports.items():
        records[ident].update(single_pass=report["passed"], dalitz_check=report["dalitz_check"],
                              projection_statuses={k: v["status"] for k, v in report["diagnostics"].items()},
                              projection_summary=report["summary"])
    return reports


def assess_candidates(journal, row, args, candidates, records, reports, gains):
    decisions, uncertain = {}, []
    required = {op: {g: [] for g in GROUPS} for op in ("add", "drop")}
    for ident, ids in candidates.items():
        fit = records[ident]
        op = fit["operation"]
        statuses = set()
        comparisons = []
        for k in ids:
            item, report = records[k], reports[k]
            statuses.add("pass" if report["passed"] else "fail" if (
                item["outcome"] in ("nonconverged", "numerical_failure") or not any(item["states"].values())
                or not report["broad_agreement"] or any(v["status"] == "present" for v in report["diagnostics"].values())
                ) else "uncertain")
            b = item["baseline_id"]
            stats = ("nll", "aic", "free_parameters")
            comparisons.append({"id": k, "baseline_id": b, "operation": op,
                                "wave_edits": state_edits(records[b]["states"], item["states"]),
                                "baseline": {**short_report(reports[b]), **{s: records[b][s] for s in stats}},
                                "variant": {**short_report(report), **{s: item[s] for s in stats}},
                                "statistics": item["comparison"]})
        single = next(iter(statuses)) if len(statuses) == 1 else "uncertain"
        drop = op == "drop"
        if single == "fail":
            decision = {"effect": "significant" if drop else "not_significant",
                        "evidence": f"Failed single-fit check; see projection reports for {ids}."}
        elif len(statuses) > 1:
            decision = {"effect": "uncertain", "evidence": f"Independent single-fit outcomes conflict: {ids}."}
        else:
            context = {"round": row["rd"], "mode": row["mode"], "candidate": ident, "target": fit["target"],
                       "operation": op, "single_fit": single, "matched_comparisons": comparisons,
                       "one_state_aic_gains": gains}
            joint = [k for k, r in records.items() if ident in r.get("source_scan_ids", []) and k not in ids]
            context["joint_controls"] = {k: {"comparison": records[k]["comparison"],
                                               "measurement": short_report(reports[k])} for k in joint}

            def validate(answer, single=single, drop=drop, comparisons=comparisons):
                text_field(answer, "evidence")
                effect = answer.get("effect")
                if effect not in SCAN_EFFECTS:
                    raise ValueError(f"Use one of {SCAN_EFFECTS}")
                if single != "pass" and effect == ("not_significant" if drop else "significant"):
                    raise ValueError("An unresolved single-fit check cannot support this model edit")
                if not drop and effect == "significant" and not any(
                    c["statistics"] and min(c["statistics"]["delta_aic_variant_minus_baseline"],
                                            c["statistics"]["delta_nll_variant_minus_baseline"]) < 0 for c in comparisons
                ):
                    raise ValueError("A significant improvement needs matched numerical support")
                return {"effect": effect, "evidence": answer["evidence"]}

            path = audit_file(journal.pwa, f"parts/{ident.replace('/', '.')}.effect.json")
            decision = ask(args, path, journal.data["run_id"], row["rd"], "effect", EFFECT, context, [], validate,
                           independent_part=True)
        decisions[ident] = {**decision, "operation": op, "single_fit": single, "measurements": ids}
        if op in required:
            if decision["effect"] == "uncertain":
                uncertain.append(ident)
            elif decision["effect"] == ("not_significant" if drop else "significant"):
                changes = state_edits(records[fit["baseline_id"]]["states"], fit["states"])[op]
                for group, names in changes.items():
                    required[op][group].extend(names)
    return decisions, uncertain, required
