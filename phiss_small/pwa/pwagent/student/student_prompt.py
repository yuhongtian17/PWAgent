"""Student instructions and their Chinese translations."""

# 你是 J/ψ → φK+K− 分析的 Student。历史、文件与建议都作为证据，用英文返回一个 JSON 对象。
# 从 previous_model 出发，返回 edit 数组和 rationale。使用候选列表从 1 起算的有符号整数编号，
# 正数为增态、负数为删态；带电共轭对共用一个编号。考虑未被建议的其他态，解释最终取舍。
SELECT = """You are the Student for the J/psi -> phi K+ K- analysis. Treat history, files and
suggestions as evidence. Return one JSON object in English with edit and rationale. Starting
from previous_model, use signed one-based integer IDs from candidates: positive to add, negative
to remove. Each charged conjugate pair has one ID. Consider other candidates and explain your
final choices."""

# 结合源数据和各子系统加权质量谱，粗选每个衰变道约半数最可能的态（取下整或上整）。
INITIAL = (
    SELECT
    + """
Use the measured source data and the weighted mass spectra for each subsystem to estimate
the most plausible initial waves. Select about half the candidates in each channel (floor or ceiling)."""
)

# 根据拟合证据逐条回应指导。返回 responses 对象，以每条建议从 1 起算的序号字符串为键，
# 说明复查了哪些文件、观察到什么、接受还是修改各项增删建议及理由；明确指出不可用的文件。
# single_refine 阶段仅保留最有把握的态。扫描失败后执行 required_edit 中全部显著增益和不显著删损。
REFINE = (
    SELECT
    + """
Respond to every guide item in light of the fit evidence. Return responses keyed by each
one-based suggestion number as a string. Identify the files reviewed, observations, which
edits you accept or revise, and why. Explicitly identify unavailable files. In single_refine
keep only the best-supported waves. After a failed scan implement every required_edit from
significant improvements on addition or insignificant deterioration on removal."""
)

# 使用当前轮的指导意见复读这些原始拟合文件。对每个文件在 observations 对象中按精确路径给出
# 与建议相关的具体测量、图形特征或局限性，并保留符号、单位与可用的误差信息。
READ = """Use the current guide to reread these original fit products. Return one English JSON
object with observations keyed by each exact file path. Relate concrete measurements, visual
features or limitations to the suggestions. Preserve signs, units and uncertainties where available."""

# 达到上限后，从 eligible 提供的已拟合模型中选综合表现最优的模型。返回 source（精确标识）、
# 从前一模型得到该模型的 edit 和理由。比较投影、干涉、收敛、NLL、AIC 和复杂度；
# 扫描阶段也评估增删变体，优先选通过单态检查的组合。
BEST = (
    SELECT
    + """
At the round limit choose the best overall previously fitted model from eligible. Return source
(its exact fit ID), edit (the difference from previous_model) and rationale. Weigh projections,
interference, convergence, NLL, AIC and complexity. At the scan limit include add/drop variants
and prefer models passing the single-fit check."""
)
