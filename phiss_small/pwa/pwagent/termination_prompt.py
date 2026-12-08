"""Acceptance criteria for the current fitted model."""

import math

from read_fit_product import GROUPS, mass_plot, state_edits

DIAGNOSTICS = ("overfitting", "underfitting", "pathological_interference", "nonconvergence")
SCAN_EFFECTS = ("significant", "not_significant", "uncertain")

# 基准拟合应与数据基本符合。用一维质量谱分别判断明显的组分冗余、明显的组分缺失、
# 以及高组分是否在整体上被其他态的干涉抵消。指出具体谱区，并用带符号的分数及误差交叉核实。
# 单凭 Dalitz 局部色块不能确立一维谱的缺波。拟合成功、大体符合且四项均无，单轮检查才通过。
MASS = """Assess whether the fitted baseline broadly agrees with the data. Judge
overfitting by clearly redundant components in the one-dimensional mass spectra,
underfitting by a clearly missing contribution there, and pathological interference
by a high component largely cancelled overall by other waves. Identify the spectrum
and region and cross-check signed fractions and uncertainties. A localized Dalitz
residual alone does not establish a missing mass component. A successful single fit
passes when it broadly agrees and all four findings are absent.
In each mass spectrum compare the tallest suspect component, the coherent total
and the data OVER THE SAME contiguous mass interval, in events per bin. A broad
component towering above both curves across populated bins is evidence of destructive
cancellation even with excellent pulls. Separately identify possible partners using
signed fractions and their errors. Integrated pair terms need not uniquely identify
the cancelling wave. Rejecting a decomposition does not require disproving a pole.
Small isolated excursions in tails or a diagonal sum above one alone are insufficient."""

# 正阈值时按失败次数/总次数 >= cvg_thr 判定。例：0.2 时 5/25 即为存在。
# 扫描检查原组合的独立基准拟合：任一达到就为存在，全部低于才为不存在。
NUMERIC = """Use random_starts.nonconvergence for the inclusive failed-start
threshold cvg_thr (5 of 25 at 0.2). For scan baselines report present if any
qualifies, absent if all fall below the threshold, otherwise uncertain."""

# 非正阈值时，依据初值结果、极小值的再现性和日志由 GPT 定性判断。
SUBJECTIVE = """Judge convergence difficulty yourself from failed starts, competing
minima, reproducibility and logs. No failed-start fraction cutoff applies."""

# 基准须通过单态检查；每个单项加态均无显著改善，每个单项删态均有显著恶化，扫描才通过。
# 以各自的同批基准计算 AIC 增益，先看单态增、删各自的常见区间，再结合参数数目、显著性和谱图判断。
# 本过程在 NLL 约 -700、自由参数约 50 时，增益大于 10 可视为较强，小于 2 可忽略；仅为示例。
# 显著改善须有较强数值证据并通过单态检查，最好有质量谱、角分布及 Dalitz 图佐证；下一轮必须加该态。
# 删态判定同理：仅轻微恶化、基本不变或更好，下一轮须删该态；删后单态检查失败即显著恶化。
# 尽量给出确定意见；仅在权衡相互冲突的证据后仍难以定论时报告不确定，并说明原因。
SCAN = """The baseline must pass the single-fit check. Each one-state addition must yield
no significant improvement and each one-state removal must cause significant deterioration.
Compare each candidate to its own batch baseline. AIC gain is baseline AIC minus
candidate AIC. Use one_state_aic_gains to describe where most additions cluster and
which stand out. Examine removals in their own distribution. For the present
J/psi -> phi K+ K- analysis, near NLL -700 with roughly 50 free parameters, a gain
above 10 can be strong and a gain below 2 can be negligible. These are illustrative,
process-specific values. Judge each scan from its observed distribution and fit evidence.
A significant improvement requires strong numerical evidence and a passing single
fit. Look for corroboration in mass, angular and Dalitz projections. Such an addition
rejects the current baseline and requires adding that wave to the next scan.
Assess removals analogously. If removing a wave produces only slight deterioration,
comparable agreement or improvement, reject the current baseline and remove that
wave in the next scan. A removal that fails the single-fit check counts as significant
deterioration. Give a definite verdict whenever the balance of evidence favors one.
For example, lower NLL and AIC may favor an addition while more free parameters
and slightly worse angular and Dalitz agreement weigh against it. Weigh the size and
reliability of those changes. Use uncertain only if the conflict still prevents a
decision, and explain which observations keep it unresolved."""


def has_mass_spectrum(fit):
    return any(mass_plot(name) for name in fit["plots"])


def mass_findings(answer, fits, *, require_observations=True):
    """Keep visual observations separate from the integrated cancellation screen."""
    checks = answer.get("mass_checks")
    if not isinstance(checks, dict):
        raise ValueError("Provide mass_checks keyed by exact spectrum paths")
    status, files = "absent", []
    evidence = []
    supported, suspected = set(), set()
    for fit in fits:
        ident = fit["id"]
        plots = [f"{ident}/figure/{p}" for p in fit["plots"] if mass_plot(p)]
        names = {w for group in fit["states"].values() for w in group}
        flags = (fit["fractions"] or {}).get("cancellation_flags", [])
        if flags:
            supported.update(w for flag in flags for w in flag["waves"] if w in names)
            files.extend([*plots, f"{ident}/fit_frac.csv", f"{ident}/fit_frac_err.csv"])
            evidence.append({"fit": ident, "signed_cancellation_flags": flags})
            if status == "absent":
                status = "uncertain"
        available = [p for p in plots if p in checks]
        missing = len(available) != len(plots)
        if require_observations and fit["success"] and plots and missing:
            raise ValueError(f"Supply same-bin mass observations for {ident}: {plots}")
        if not fit["success"] or not plots or fit.get("missing_mass_plots"):
            evidence.append({"fit": ident, "success": fit["success"], "mass_spectra": plots,
                             "missing_projections": fit.get("missing_mass_plots", [])})
            if status == "absent":
                status = "uncertain"
        for path in available:
            item = checks[path]
            if not isinstance(item, dict) or item.get("status") not in ("present", "absent", "uncertain"):
                raise ValueError(f"Invalid mass check for {path}")
            local = item["status"]
            involved = item.get("waves")
            if (not isinstance(involved, list) or not all(isinstance(w, str) and w in names for w in involved)
                    or not isinstance(item.get("evidence"), str) or not item["evidence"].strip()):
                raise ValueError(f"Name fitted waves and provide visual evidence for {path}")
            if local != "uncertain" or item.get("heights") is not None:
                region, heights = item.get("mass_range_GeV"), item.get("heights")
                if (not isinstance(region, list) or len(region) != 2
                        or not isinstance(heights, list) or len(heights) != 3
                        or not all(type(x) in (int, float) and math.isfinite(x) for x in region + heights)
                        or not 0 <= region[0] < region[1] or min(heights[:2]) < 0
                        or type(item.get("sustained")) is not bool):
                    raise ValueError(f"Provide a mass interval, waves, three same-bin heights and sustained for {path}")
                component, total, data = heights
                if item["sustained"] and max(total, data) > 0 and component >= 2 * max(total, data):
                    local = "present"
            if local != "absent":
                evidence.append({**item, "file": path, "status": local})
                if local == "present":
                    supported.update(involved)
                else:
                    suspected.update(involved)
                files.extend([path, f"{ident}/fit_frac.csv", f"{ident}/fit_frac_err.csv"])
                if local == "present" or status == "absent":
                    status = local
    return status, sorted(supported or suspected), list(dict.fromkeys(files)), evidence


def scan_assessment(answer, candidates, records, baselines, cvg_thr):
    result = baseline_assessment(answer, baselines, cvg_thr)
    verdicts = answer.get("candidates")
    if not isinstance(verdicts, dict) or set(verdicts) != set(candidates):
        raise ValueError("Provide exactly one candidates entry for every candidate ID")
    decisions = {}
    uncertain = []
    required = {op: {g: [] for g in GROUPS} for op in ("add", "drop")}
    for ident, ids in candidates.items():
        item = verdicts[ident]
        operation = records[ident]["operation"]
        drop = operation == "drop"
        if (not isinstance(item, dict) or item.get("effect") not in SCAN_EFFECTS
                or item.get("single_fit") not in ("pass", "fail", "uncertain")
                or not isinstance(item.get("evidence"), str) or not item["evidence"].strip()):
            raise ValueError(f"{ident}: give single_fit, effect ({', '.join(SCAN_EFFECTS)}), and evidence")
        fits = [records[k] for k in ids]
        single = item["single_fit"]
        local, _, _, reasons = mass_findings(answer, fits, require_observations=single == "pass")
        failed_ids = [f["id"] for f in fits if f["outcome"] in ("nonconverged", "numerical_failure")
                      or not any(f["states"].values())
                      or (cvg_thr > 0 and f["random_starts"]["nonconvergence"] == "present")]
        if len(failed_ids) == len(fits) or local == "present":
            single = "fail"
        elif local == "uncertain" and single == "pass":
            single = "uncertain"
        elif failed_ids and single == "pass":
            raise ValueError(f"{ident}: account for failed repeat measurements {failed_ids} "
                             "and assess whether the single-fit check failed or remains uncertain")
        elif single == "pass" and not any(f["success"] and has_mass_spectrum(f) for f in fits):
            raise ValueError(f"{ident}: a passing single-fit check requires a fitted mass spectrum")
        if single == "pass" and cvg_thr > 0 and any(
                f["random_starts"]["nonconvergence"] == "uncertain" for f in fits):
            single = "uncertain"
        effect = item["effect"]
        if single == "fail":
            effect = "significant" if drop else "not_significant"
        elif single == "uncertain" and not drop and effect == "significant":
            effect = "uncertain"
        elif drop and single == "uncertain" and effect == "not_significant":
            effect = "uncertain"
        elif not drop and effect == "significant":
            comparisons = [f["comparison"] for f in fits if f["comparison"]]
            favorable = any(c["delta_aic_variant_minus_baseline"] < 0 or c["delta_nll_variant_minus_baseline"] < 0
                            for c in comparisons)
            if single != "pass" or not favorable:
                raise ValueError(f"{ident}: significant improvement requires a passing fit and "
                                 "numerical support from a matched comparison")
        decisions[ident] = {**item, "operation": operation, "single_fit": single, "effect": effect}
        if reasons:
            decisions[ident]["interference_evidence"] = reasons
        if failed_ids:
            decisions[ident]["failed_single_fit_measurements"] = failed_ids
        if operation in ("add", "drop"):
            if effect == "uncertain":
                uncertain.append(ident)
            elif effect == ("not_significant" if drop else "significant"):
                changes = state_edits(baselines[0]["states"], records[ident]["states"])[operation]
                for group, names in changes.items():
                    required[operation][group].extend(names)
                result["passed"] = False
    result.update(candidates=decisions, uncertain_combos=uncertain, required_edits=required,
                  passed=result["passed"] and not uncertain)
    return result


def baseline_assessment(answer, baselines, cvg_thr):
    result = dict(answer)
    local, waves, files, reasons = mass_findings(answer, baselines)
    findings = answer.get("diagnostics")
    if not isinstance(findings, dict) or not isinstance(findings.get("pathological_interference"), dict):
        raise ValueError("Provide pathological_interference under diagnostics")
    original = findings["pathological_interference"]
    if original.get("status") in ("present", "uncertain") and local == "absent":
        raise ValueError("Show the suspected baseline projection in mass_checks and explain the local observation")
    if local in ("present", "uncertain") and original.get("status") != local:
        findings = {**findings, "pathological_interference": {"status": local,
                    "evidence": f"Mass-projection and signed-fraction checks give {local}. See interference_evidence."}}
    result.update(diagnostics=findings, interference_waves=waves, interference_files=files, interference_evidence=reasons)
    if cvg_thr > 0 and isinstance(answer.get("diagnostics"), dict):
        counts = ", ".join(f"{f['id']}: {f['random_starts']['failed']} failed, "
                           f"{f['random_starts']['reported']}/{f['random_starts']['expected']} reported"
                           for f in baselines)
        result["diagnostics"] = {**findings, "nonconvergence": {
            "status": baseline_nonconvergence(baselines), "evidence": f"{counts}; threshold {cvg_thr:g}."}}
    result["baseline_single_passed"] = result["passed"] = review_passes(result, baselines)
    return result


def termination_prompt(mode, cvg_thr):
    parts = [MASS, NUMERIC if cvg_thr > 0 else SUBJECTIVE]
    if mode == "combine_judge":
        parts.append(SCAN)
    return "\n".join(parts)


def baseline_nonconvergence(baselines):
    observed = {f["random_starts"]["nonconvergence"] for f in baselines}
    return "present" if "present" in observed else "absent" if observed == {"absent"} else "uncertain"


def review_passes(answer, baselines):
    agrees = answer.get("broad_agreement")
    findings = answer.get("diagnostics")
    if type(agrees) is not bool:
        raise ValueError("broad_agreement must be boolean")
    if not isinstance(findings, dict) or set(findings) != set(DIAGNOSTICS):
        raise ValueError(f"Assess all four diagnostics: {DIAGNOSTICS}")
    for item in findings.values():
        if (not isinstance(item, dict) or item.get("status") not in ("absent", "present", "uncertain")
                or not isinstance(item.get("evidence"), str) or not item["evidence"].strip()):
            raise ValueError("Each diagnostic requires a status and specific evidence")
    return agrees and all(f["success"] and has_mass_spectrum(f) for f in baselines) and all(
        v["status"] == "absent" for v in findings.values())
