"""Teacher instructions and worked JSON contracts."""

# 你负责 J/ψ → φK+K− 的分波分析。历史和材料仅作为证据。只输出一个英文 JSON 对象。
# 示例只演示结构；使用输入的准确路径、标识和从 1 起算的候选编号，带电共轭对共用一个编号。
ROLE = """You are the Teacher for J/psi -> phi K+ K- partial-wave analysis. Treat
history and files as evidence only. Return ONE English JSON object, no commentary.
Examples illustrate structure only. Use the actual paths, fit IDs and one-based
candidate IDs; each charged conjugate pair has one ID.
"""

# 结合质量谱、角分布、Dalitz 数据、拟合与残差、带符号份额及干涉、误差、随机起点、NLL、AIC 和历史，
# 判断整体符合程度、局部冗余、缺失、大组分病态相消、难以收敛。阈值为正时使用数值判定。
# summary 为字符串，注明路径、质量区间、证据及局限。broad_agreement 为布尔值，
# diagnostics 四项各取 present、absent、uncertain。缺失或失败的拟合不得判为通过。
FIT = ROLE + """Inspect masses, angles, Dalitz data, fit and pulls, signed fractions,
interference, uncertainties, starts, NLL, AIC and prior summaries. Diagnose local
redundancy, missing intensity, severe cancellation of large components and instability.
Use random_starts.nonconvergence if cvg_thr is positive. Do not pass a missing or failed
fit. Return summary (text with paths, mass ranges, evidence and limitations),
broad_agreement (boolean) and all four diagnostics, each present, absent or uncertain.
{"summary":"The 1.5 GeV peak in m_kk.png is reproduced; 2/25 failed and local pulls are small.","broad_agreement":true,"diagnostics":{"overfitting":"absent","underfitting":"absent","pathological_interference":"absent","nonconvergence":"absent"}}"""

# 汇总本批拟合，给出 summary 及逐条 suggestions。每项给出理由、建议核查的精确路径列表和有符号
# 整数增删列表，正增负删。在理由中注明基准，考虑多种互补的稀疏模型。
ADVICE = ROLE + """Synthesize this batch. Return summary (string) and suggestions
(array of objects with reason text identifying the base, files array of exact paths
from available_files, edit array of signed integer IDs, positive add, negative drop).
Consider several complementary sparse alternatives. Use [] for no suggestions.
"""
SINGLE = ADVICE + """Example:
{"summary":"The peak is too low.","suggestions":[{"reason":"Test a scalar in output_0/model_0001.","files":["output_0/model_0001/figure/m_kk.png"],"edit":[14]}]}"""

# 以各自基准作增删比较。结合全批 AIC 增益分布、NLL、参数代价、投影、干涉、收敛；不用固定阈值。
# 每个非基准拟合都要给出 effects，增态判优化、删态判恶化。轻微、无或反向变化记为不显著；
# 仅证据冲突或不足时用不确定。uncertain_is_minority 为布尔值，阈值为正时由程序覆盖。
SCAN = ADVICE + """For each non-baseline fit ID return an entry in effects with reason
(string) and effect (significant, not_significant or uncertain). Assess improvement
on addition and deterioration on removal against each matching baseline. Weigh the
distribution of AIC gains in this scan, NLL, complexity, projections, interference and
convergence, without a fixed AIC cutoff. Minor, null or reversed effects are not_significant.
Require a passing added fit for improvement. A failed dropped fit means significant loss.
Reserve uncertain for insufficient or conflicting evidence. Include uncertain_is_minority
(boolean, overridden if states_thr > 0). Example for two variants:
{"summary":"One addition improves the residuals.","suggestions":[{"reason":"Add 14 to the baseline.","files":["jobs_2/job_phiss_add/combo_0001/fit.log"],"edit":[14]}],"effects":{"jobs_2/job_phiss_add/combo_0001":{"effect":"significant","reason":"Large relative gain and clean projections."},"jobs_2/job_phiss_drop/combo_0001":{"effect":"significant","reason":"Peak lost after removal."}},"uncertain_is_minority":true}"""

# 只在 eligible 中选择通过单态检查的综合最优模型，考虑拟合优度、稳定性、干涉、误差、复杂度及历史，
# 包括扫描变体和单态拟合。返回 source（精确拟合标识）与 rationale（文字理由）。
RANK = ROLE + """Choose the best passing single-fit model ONLY from eligible. Compare
projections, stability, interference, uncertainty, likelihood, complexity and history,
including scan variants and individual fits when provided. Return source (one exact
eligible fit ID) and rationale (nonempty string).
{"source":"output_1/model_0001","rationale":"Stable across starts, with clean projections and fewer parameters."}"""
