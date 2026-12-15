# PWAgent | J/ψ → φ K⁺K⁻ 共振态选择

PWAgent 在候选目录中搜索振幅模型。System 管理任务、记录和续跑，Teacher 看拟合产品、判断和排序，Student 复查证据并提出新模型。快速拟合用于搜索，最终模型必须通过原版 tf-pwa 单态复核所开启的扫描流程，并且**同一基准的快速扫描和原版扫描都要通过**。

## 启动

在已安装本项目 tf-pwa 的 Linux 环境中运行。测试环境为 Python 3.12、TensorFlow 2.20、单张 RTX 4090。数据路径见 `config/config_phiss.yaml`，默认使用 `../dat` 中的 09 样本。安装及输入目录沿用 `/home/inituser/Workspace/pwa312/` 下的部署。

```bash
conda activate pwa312
cd /home/inituser/Workspace/pwa312/phiss_small/pwa
# 预先通过环境设置 PWA_API_KEY。不要把密钥写入源码或审计文件。
bash main_pwagent.sh
# 中断后补齐末批并从其 Teacher 复审开始
bash main_pwagent.sh --auto-resume
# 回到第 2 批之前，重新审阅第 1 批的结果
bash main_pwagent.sh --resume 2
```

| 选项 | 默认值 | 含义 |
|---|---|---|
| `--single_judge_max_rd` | 50 | 单态检查中 Student 补充选态的批数上限 |
| `--combine_judge_max_rd` | 5 | 扫描检查中 Student 补充选态的批数上限 |
| `--cvg_thr` | 0.2 | 未收敛比例大于等于此值即判难以收敛。非正时由 Teacher 判断 |
| `--states_thr` | 0.2 | 不确定比例严格小于此值视作少数。非正时由 Teacher 判断 |
| `--max_attempts` | 10 | 单次 API 步骤的最大尝试次数 |
| `--api-url` | `https://zgc.apihy.com/v1` | 可用 `PWA_API_URL` 覆盖，使用 Chat Completions |
| `--api-model` | `gpt-6-astra` | 可用 `PWA_API_MODEL` 覆盖，须支持图片 |
| `--api-key` | `PWA_API_KEY` | 供应商密钥，无内置有效密钥 |
| `--timeout` | 180 | 每次请求超时秒数 |
| `--print-iter` | 100 | BFGS 进度间隔，0 关闭进度输出 |
| `--gpus` | 继承设备可见性 | 如 `0,1`，快速批次按模型分发至独立进程 |
| `--python-bin`、`--tf-pwa-root` | 当前解释器、`../../tf-pwa` | 对应 `PYTHON_BIN`、`TF_PWA_ROOT` |
| `--data-dir` | `../dat` | Student 初选时的源数据目录。拟合路径仍取 YAML |

机器上仅有一张卡时可省略 `--gpus`。多卡并行的单位是模型或扫描组合，每个进程独立绑定一张卡，在进程内复用积分矩阵。单个模型的 25 个初值依次优化。原版复核沿用原驱动。多卡分发代码已提供，本次只有单卡可实测。

## 推理流程

### 1. single_init

从 `config/States_phiss_all.yaml` 读取候选。按 kstp 原序将 p、m 共轭对合成一个编号，再接 kk 原序，编号从 1 开始。当前有 11 对 φK* 和 15 个 K⁺K⁻ 共振态。共轭对必须同时出现，拟合时展开回三组 YAML。

若存在 `config/States_phiss_fix_init.yaml`，本地检查后用作初始模型。否则 Student 根据四动量、权重和三个子系统的加权质量谱，以每个衰变道约一半为目标初选。系统用 fast_tf_pwa 做一次单态拟合，随后直接进入单态检查。

### 2. single_judge

1. Teacher 读取上一批每个模型的拟合日志、参数、拟合份额及误差、协方差、质量谱、角分布和 Dalitz 图，逐个判断并给出建议。输入还包括先前的摘要。
2. 如果有通过者，由 Teacher 在通过者中选优。System 为选中模型启动独立的原版 tf-pwa 单态拟合，Teacher 以相同规则重审。通过后，以该模型做快速增删态扫描并进入 combine_judge。复核失败则先尝试本批其余通过者，每个最多复核一次。
3. 无可用通过者时，Student 复查最新拟合证据并回应建议，提出新一批模型。System 用 fast_tf_pwa 逐一拟合，回到步骤 1。

单态通过要求拟合产物有效、整体符合，并且局部过拟合、欠拟合、严重病态干涉、难以收敛均为 absent。任一 present 则失败，有 uncertain 也不能直接通过。在默认阈值下，25 次中有至少 5 次未收敛即为难以收敛，即使有可用的最优解也一样。

### 3. combine_judge

1. 每次扫描包含 add、drop 两个清单，各有独立的 combo_0000 基准，分别遍历所有可增、可删逻辑态。当前共 26 个变体加 2 个基准。系统核对覆盖范围、共轭配对及基准一致性。
2. Teacher 逐个分析后，针对每个变体判断增态是否显著优化，或删态是否显著恶化。结合对应基准、全批 AIC 增益分布、NLL、自由参数、收敛、干涉与投影，避免固定 AIC 截断。轻微、持平或反向变化视为不显著，矛盾或缺失证据才考虑不确定。增态拟合失败不能支持优化，删态拟合失败视为显著恶化。
3. 两份基准均通过单态检查、没有应执行的显著增益或不显著删损，且不确定项只占少数时，扫描通过。默认 26 个变体中最多 5 个不确定。快速扫描通过时，System 用原版 tf-pwa 对同一基准重新做完整扫描。两次都通过才写 `config/States_phiss_fix_best.yaml`。一致性指同模型、同候选范围、两次最终判定均通过，允许个别不确定项不同。
4. 任一次扫描未通过时，Student 根据该次指导提出新模型，按批用 fast_tf_pwa 做单态拟合。Teacher 从 **combine_judge 阶段全部已通过单态检查的拟合** 中选综合最优者，范围包括历史扫描的基准、增删变体、复核结果和零散单态拟合。再以它为基准做快速扫描。如果没有通过者，继续补充新模型。

### 批次、去重和上限

- 每批 Student 提议 1 至 `len(candidates)+1` 个模型，当前最多 27 个。每项通过 `base` 指定本次指导中一个单态或扫描基准的完整拟合 ID，用 `edit` 给出相对该模型的增删。正整数增加，负整数删除。过滤重复、矛盾、越界或无效增删并报警，统一排序后判重。空振幅、同批重复、重复历史单态拟合会要求纠正。
- 初选、历次 Student 单态批次及原版单态复核都计入历史单态集合。仅在增删扫描出现的组合可单独再拟合。System 为验证而重复拟合同一模型属于设计内复核。扫描证据要求的 `required_edit` 必须在新批次内全部覆盖，可以分布在不同模型上。
- 全局 `rd` 从 0 开始，每个实际执行的批次（含复核、扫描）递增一次。50/5 两个上限分别只统计该阶段的 Student 补充批次。初选、排序、复核和扫描不消耗额度。最后一批仍完整检查。若仍需补充但次数已用尽，程序明确停止，保留断点，不将未验证模型写为最佳结果。调高对应上限后可续跑。

## 文件和断点

| 路径 | 内容 |
|---|---|
| `config/States_phiss_select.json` | 候选表和分批模型，包含全局 rd、阶段、类型、后端及 models |
| `config/States_phiss_trajectory.json` | 权威记录，包含发起批次的原因、模型、教师结论、选优依据和目录 |
| `config/States_phiss_fix_{rd}_{序号:04d}.yaml` | 该批各模型，序号从 1 开始，扫描只写基准 |
| `output_{rd}/model_0001/` 等 | 单态产品，含 fit.log、final_params.json、误差矩阵、份额表和 figure |
| `jobs_{rd}/job_phiss_{add,drop}/` | combos.txt、每个 combo 的配置与拟合结果 |
| `config/audit/student_{rd}.audit.json` | Student 调用和纠错过程 |
| `config/audit/{output或jobs}_{rd}.{guide或audit}.json` | Teacher 批次判断、调用及完整原始回答 |
| `backup_resume_{rd}/attempt_{id}/` | 回退前的两份记录、审计目录、后续配置与结果 |

系统在拟合前保存计划，在审阅后保存结论，以文件锁防止并发写入。不带恢复选项会备份已有编号结果并从头开始。`--auto-resume` 根据轨迹补齐最后一批尚未完成的任务，保留成功任务，从该批 Teacher 重新评估。`--resume N` 保留前 N 批，重新审阅 N−1，要求其完整。25 个起点全不收敛属于可分析的失败结果，基础设施中断则需要补跑。旧版单模型轨迹不能直接续接。不要在续跑中改变候选顺序、数据或物理配置。

## API 合同

提示词位于 `pwagent/teacher/teacher_prompt.py` 与 `pwagent/student/student_prompt.py`，含英文指令、中文注释和完整 JSON 示例。以本次请求里的精确 ID 和路径替换示例。

| 步骤 | 返回结构 |
|---|---|
| Teacher FIT | summary 字符串、broad_agreement 布尔值、diagnostics 四个诊断标签 |
| Teacher SINGLE | summary 和 suggestions，每项包含 reason、files、edit |
| Teacher SCAN | 另含 effects（每个非基准拟合 ID 对应 effect、reason）、uncertain_is_minority 布尔值 |
| Teacher RANK | source 为 eligible 中的完整拟合 ID，rationale 为理由 |
| Student INITIAL | edit 为候选编号数组，rationale 为理由 |
| Student READ | observations 对象，精确路径到非空字符串 |
| Student PROPOSE | models 数组，每项含 base 和 edit，另有 rationale 以及以建议序号字符串为键的 responses |

只要能唯一识别出完整对象，Markdown 包裹、说明文字、尾逗号和多余的闭合括号可报警后继续。复读结果也接受路径直接作顶层键、路径下嵌套 observation 的形式。部分缺失项给出 Warning，整批未提取到任何观测则重试。多值、重复键、非有限数、截断或无法满足关键约束时返回具体错误、上次回答和累计纠错信息，直至达到重试上限。审计含源数据、原始图片和模型回答，正式运行会将这些材料发往所配置的 API。

## fast_tf_pwa 的计算与验证

`fast_tf_pwa/kernel.py` 复用 tf-pwa 的 cached_shape 复振幅和约束变量。设 D 为观测样本振幅基底，c 为总振幅和两级 LS 耦合的乘积向量，G 为相空间加权 Gram 矩阵。每次迭代求

```text
I_e = sum_spin |(D c)_e|²
NLL = sum(w) log(c† G c) − sum_e w_e clip_log(I_e)
```

w 和相空间权重直接取自 tf-pwa 的 FCN。固定线形使得 G 能预先计算。似然中合并共享相同耦合的列，计算分波份额时保留独立的正负电荷分量。无效率相空间的 300,000 个事件按块积分，同一进程的一批模型共用结果。用解析梯度、解析 Hessian 和完整协方差传播误差。保持双精度、25 次初值、SciPy BFGS、maxiter=5000、gtol=0.001，取成功且 NLL 有限的最小值。每个新模型首个初值与原版核对 NLL 和梯度。适用范围为本项目固定线形、极坐标、六个自旋分量、单组数据的 phiss 配置。浮动线形、额外约束等应改用原版或重新验证。

```bash
# 独立运行。省略 --backend 时两个脚本仍默认原版
bash main_single.sh --backend fast --states-file config/States_phiss_fix.yaml --output-dir output_fast
bash main_combine.sh --backend fast --jobs-root jobs_fast --gpus 0
# 如需重新生成原版对照，在独立目录执行
bash main_combine.sh --backend tf_pwa --jobs-root jobs_reference
python -B fast_tf_pwa/validate.py --reference jobs_reference
python -B fast_tf_pwa/validate.py --reference jobs_reference --scan jobs_fast
# 无 API 的单元测试，以及真实拟合、模拟 HTTP 回答的三候选集成测试
python -B -m unittest discover -s tests -v
python -B tests/smoke.py
```

### 2026-12-16 单卡对照

使用服务器原始 `jobs` 与 `States_phiss_all.yaml`、`States_phiss_fix.yaml`。快速扫描 17 个 add 目录和 11 个 drop 目录，含两份独立基准，共 700 次起点。先由原有清单脚本生成任务，再调用 `python -Bu fast_tf_pwa/fit.py --jobs-root <清单目录> --seed 1704 --gpus 0`。批内实测 **401.02 秒**，含相空间预计算、优化、误差、份额及绘图，不含启动解释器、导入依赖和生成清单。原版日志从 2026-12-04 01:26:26 到 07:59:51 末次迭代，相隔约 6 小时 33 分钟，按此粗估约 59 倍。用户以往约 12 小时的经验耗时对应约 108 倍。两者均为历史参照，本次未重跑完整原版扫描。

| 在同一组原版参数上重算的量 | 28 个目录中的最大差异 |
|---|---:|
| 保存的 NLL 绝对差 | 1.14 × 10⁻¹² |
| 实时原版梯度分量绝对差 | 2.42 × 10⁻¹¹ |
| 拟合份额及干涉项绝对差 | 4.45 × 10⁻¹⁶ |
| 份额误差绝对差（独立重算协方差） | 6.78 × 10⁻¹³ |
| 协方差矩阵相对 Frobenius 范数差 | 1.13 × 10⁻¹⁰ |

独立随机拟合比较的是各自 25 个初值中的最优收敛解。28 组均输出全部产品，24 组 NLL 绝对差低于 10⁻⁷，中位数为 3.04 × 10⁻¹¹。其余四组如下，正差表示快速版的最优 NLL 更高。

| 操作 | 快速版 NLL − 原版 NLL |
|---|---:|
| 增 f2(1565) | +2.450676 |
| 增 K2(1770) 共轭对 | +2.541010 |
| 删 K2(1820) 共轭对 | −0.199554 |
| 删 K2(2250) 共轭对 | +0.349100 |

原版 700 次中 10 次未收敛，快速版为 13 次。在默认 20% 阈值下，两者都只有增 K2(1770) 一项触发难以收敛。参数点上数值相符并不保证独立初值到达同一极小值，尤其是存在强干涉的模型。最终选择仍须按上述流程复核。原始 jobs 与临时验证目录已按要求清理，仅保留本节结果。
