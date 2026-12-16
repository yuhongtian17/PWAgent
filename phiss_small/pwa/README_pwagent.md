# PWAgent | J/ψ → φ K⁺K⁻ 共振态选择

PWAgent 在候选目录中搜索振幅模型。System 管理任务、记录和续跑，Teacher 看拟合产品、判断和排序，Student 复查证据并提出新模型。快速拟合用于搜索，最终模型必须通过原版 tf-pwa 单态复核所开启的扫描流程，并且**同一基准的快速扫描和原版扫描都要通过**。

## 启动

在已安装本项目 tf-pwa 的 Linux 环境中运行。测试环境为 Python 3.12、TensorFlow 2.20、单张 RTX 4090。数据路径见 `config/config_phiss.yaml`，默认使用 `../dat` 中的 09 样本。安装及输入目录沿用 `/home/inituser/Workspace/pwa312/` 下的部署。

```bash
conda activate pwa312
cd /home/inituser/Workspace/pwa312/phiss_small/pwa
# 预先通过环境设置 PWA_API_KEY。不要把密钥写入源码或审计文件。
bash main_pwagent.sh
# 中断后补齐未完成的末批，保留已完成审阅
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

每批先读当前模型，再结合新证据重审历史待定项，最后汇总、建议、排序。初选的拟合也归到本阶段评判。

1. Teacher 查看质量谱、角分布、Dalitz 数据和拟合投影、pull、带符号份额与误差、协方差及 25 次起点结果。逐项输入包含同批和历史中候选集合相同或仅差一项的对照、相应参数代价及 NLL、AIC 差值。
2. 当出现新拟合成功的同模型或单项增删对照时，重新读取本阶段相关的历史 `uncertain` 项的原始产品，连同上次诊断和新对照进行 `reassess`。若改判必须逐项解释。复审事件附在新批，原批仍保留首次判定。仅重读不占拟合次数。缺少原始产品或最优 NLL 与记录不符时停止，避免拿错证据。
3. 对本阶段通过的快速单态结果排序，包括历史复审后新通过的结果。已被原版复核过的快速拟合 ID 不重复送审。System 按选出的 ID 和完整候选集合，启动原版 tf-pwa 独立拟合。
4. 原版评估同时提供快速版和原版的原始图、拟合产品摘要、起点结果、原版减快速版的指标差及先前诊断。原版仍按相同规则独立判定。任何变化都要在 `changes` 下解释对应字段。快速版与其原版复核都通过后，才以相同模型进入快速扫描。若原版待定，后续直接对照也能让它重审，晋级时仍须对应的快速版通过。
5. 复核未通过时，先考虑还未复核的其他通过者。没有可用通过者时 Student 复查证据并回应建议，提交下一批快速拟合。

#### 如何区分单态诊断与多解稳定性

单态通过要求拟合成功、整体符合，且四项诊断均为 `absent`。拟合失败、整体不符或任一项 `present` 则失败。无明确失败但有 `uncertain` 时保留待定。

| 诊断 | 判为 present 所需的证据 |
|---|---|
| 过拟合 | 能定位具体通道与质量段，并说明冗余结构及证据 |
| 欠拟合 | 能定位具体通道与质量段，并说明模型未描述好的结构及证据 |
| 严重病态干涉 | 能指出相消的已拟合共振态及带符号贡献，区分一般干涉和大组分病态相消 |
| 难以收敛 | 正阈值按实际未收敛比例判断。默认 25 次中至少 5 次失败就触发。非正阈值由 Teacher 判断 |

前三项没有定位到相应问题时明确给出 `absent`。只有实质性相反证据难以取舍时使用 `uncertain`，同时写出支持与反对证据。局部孤立负偏差、多个极小值、条件数较大或缺少竞争解份额本身不能作此依据。多解与物理解读风险写入摘要。提示词不设置固定的 pull、AIC、相关系数或份额判别线。

### 3. combine_judge

当前 26 个逻辑候选各生成一个增态或删态变体。add、drop 清单各有独立的 `combo_0000` 基准。System 核对清单覆盖范围、带电共轭配对及两份基准一致性。每个变体先做单态判定，再相对本组基准评价变化。结合全批增益分布、NLL、AIC、自由参数、投影、收敛和干涉综合判断。

| 操作 | significant | not_significant | 支持保留基准的结论 |
|---|---|---|---|
| 增态 | 显著优化 | 轻微优化、持平或恶化 | not_significant |
| 删态 | 显著恶化 | 轻微恶化、持平或优化 | significant |

- 只有多项证据方向相反且难以下结论时，才允许变体效应为 `uncertain`，必须列明双方证据。单态待定不直接决定变体效应。增态单态检查失败按未显著优化处理，删态单态检查失败按显著恶化处理。
- 两份基准都通过单态检查、所有确定项支持保留基准、待定项只占少数，扫描才通过。`states_thr > 0` 时分母为实际变体总数，不计两份基准。比例必须**严格小于**阈值。默认 26 态最多允许 5 个不确定，6 个即未通过。非正阈值采用 Teacher 返回的 `uncertain_is_minority`。
- 快速扫描通过后，对完全相同的基准启动原版扫描。按 add/drop、组合 ID、候选集合及编辑配对，分别比较单态证据及扫描效应。变体效应若改变，须说明 `change_reason`。两次扫描最终均通过才写 `config/States_phiss_fix_best.yaml`，不要求逐项标签完全相同。
- 任一次扫描未通过，系统将显著增益或不显著删损作为需回应的意见交给 Student。Student 可采纳、修订或驳回。补充单态拟合后，Teacher 从本阶段全部有效通过项中综合选优，包括历史扫描基准、变体、原版结果、零散单态及复审通过项。下一步对选定模型做快速扫描。没有通过项则继续补充模型。历史复审不追溯性改写已有扫描的通过结论。

### 4. 选态、历史查询与计数

- Teacher 建议必须写明已有拟合 ID、相对增删、依据和可读文件。动作仅为 `compare`（比较完整历史目标）或 `fit`（提出拟合）。System 计算实际目标集合并附上已有结果的 ID。目标已拟合多次时，拟合建议自动转成历史对照。
- Student 能复读提示所列的投影、日志与起点摘要、最佳参数、份额表、误差矩阵信息和快速版终点文件。Teacher 不要求 Student 执行程序、指定初值、重启某个终点、重做分箱、计算未保存的其他解份额或指定计算后端。
- Student 按建议序号逐条作答，可用 `accept`、`revise`、`reject`，给出文件或历史 ID、观测与理由。采纳拟合建议必须包含该目标。采纳历史对照不需要重跑。对扫描结论也可提出有证据的异议。系统保留反驳和原建议，后续 Teacher 能看到近期异议。
- 每批提交 1 至 `len(candidates)+1` 个模型，当前最多 27 个。可从任意历史非空拟合 ID 出发，包括以前批次的优质模型和扫描变体。正整数增态，负整数删态，显式空数组表示原样再试。候选按编号排序后判重，同批不能重复。无效编辑会警告，过滤后为空的非空提案须更正，防止误触重复拟合。
- **按完整振幅集合计数**，不按单个共振态计数。Student 提交的目标此前最多拟合过一次，第二次要说明目的。初选、单态、原版复核和扫描中的每个非空拟合记录都计入，包含未收敛结果。25 个起点合计为一次。System 必需的复核和扫描不受 Student 提议限制。校验重复时保留首次回答中已合法的对照集合，只修复冲突项。
- 全局 `rd` 从 0 开始，每个实际执行的批次递增一次。50 和 5 的上限分别只统计各阶段 Student 补充的快速单态批次。初选、重审、排序、原版复核和扫描不消耗该额度。最后一批仍完整审阅，达到上限时保留断点，不写未经验证的最佳配置。

## 轨迹、模型库与断点

| 文件 | 作用 |
|---|---|
| `config/States_phiss_trajectory.json` | 版本 2 的权威流水，拟合前保存计划，完成审阅后记录提议、回应、判定、复审、配对来源及选优决定 |
| `config/States_phiss_select.json` | 从流水重建的查询索引，含 models、fits、matched_edits、objections、scans 和批次目录 |
| `config/audit/{output或jobs}_{rd}.guide.json` | 本批判断、证据、复审、建议及扫描效应或后续动作 |
| `config/audit/{student或output或jobs}_{rd}.audit.json` | 实际请求、原始回答、校验错误、重试、警告与最终校验结果，逐拟合步骤附比较对象及配对来源 |
| `config/States_phiss_fix_{rd}_{序号:04d}.yaml` | 各模型的输入，扫描只写基准 |
| `output_{rd}/model_0001/` 等 | 单态结果，含日志、最佳参数、误差矩阵、份额表、图及快速版的 endpoints.json |
| `jobs_{rd}/job_phiss_{add,drop}/` | 扫描清单和组合目录 |
| `backup_resume_{rd}/attempt_{id}/` | 显式回退或重新开始前保存的记录与相关结果 |

索引按排序后以逗号连接的候选编号查询。每个集合有历次 `fit_ids`、次数、最近 AIC 和诊断、全部已见单项邻居。每个拟合 ID 可追溯后端、阶段、估计值、干涉、协方差、诊断和历次 `revisions`。按态汇总的配对比较使用各集合最近一次有记录的结果，缺少有效 AIC 的对照不计入。它用于选择下一批有区分力的对照，不能当作统计显著性。推理时传入精简目录、相关对照、分组代表、近期扫描和异议，避免反复拼接全量文字摘要。

```python
import json
from pathlib import Path

db = json.loads(Path("config/States_phiss_select.json").read_text(encoding="utf-8"))
model = db["models"].get("6,10,12,16,17,20")
if model:
    print(model["count"], model["one_edit"])
    for ident in model["fit_ids"]:
        fit = db["fits"][ident]
        print(ident, fit["aic"], fit["single_check"], fit["revisions"])
```

`--auto-resume` 优先保留已完成的审阅并从流水重建索引。末批尚未完成时补齐缺失产品并重审该批。显式 `--resume N` 保留前 N 批，重新审阅 N−1，要求该批拟合完整。0 表示重新开始。文件锁避免并发写入。不要在续跑中改变物理输入、候选顺序或诊断阈值。前一版流水不能直接续接。

## API 合同

两个提示词模块均提供英文指令和完整 JSON 示例，实际回答须使用当前请求的拟合 ID、文件路径和候选编号。

| 步骤 | 回答字段 |
|---|---|
| Teacher FIT / reassess | summary、broad_agreement、diagnostics、evidence、changes。质量问题定位到 channel、range_GeV 和 reason，干涉指定 waves 和 reason，不确定给出 for 和 against |
| Teacher SINGLE | summary 与 suggestions，建议含 action、base、edit、files、reason |
| Teacher SCAN | 另含 effects 和 uncertain_is_minority。effects 精确覆盖每个非基准 ID，填写 effect 和 reason，不确定时给出 conflict，原版改判时给出 change_reason |
| Teacher RANK | source 必须来自 eligible，并提供 rationale |
| Student INITIAL | edit、rationale |
| Student READ | observations 按精确路径给出观测文本 |
| Student PROPOSE | responses 逐条给出 decision、reason，另有 rationale 和 models，每项含 base、edit、reason |

Markdown 包裹、可识别的说明文字、尾逗号、冗余闭括号等可唯一解析的格式问题只报警。多值、重复键、非有限值、截断、关键字段错误等会把原回答与具体错误反馈给模型。审计保留完整材料。正式运行会把所需源数据、图像及历史证据发给配置的 API。

## fast_tf_pwa 的计算与验证

`fast_tf_pwa/kernel.py` 复用 tf-pwa 的 cached_shape 复振幅和约束变量。设 D 为观测样本振幅基底，c 为总振幅和两级 LS 耦合的乘积向量，G 为相空间加权 Gram 矩阵。每次迭代求

```text
I_e = sum_spin |(D c)_e|²
NLL = sum(w) log(c† G c) − sum_e w_e clip_log(I_e)
```

w 和相空间权重直接取自 tf-pwa 的 FCN。固定线形使得 G 能预先计算。似然中合并共享相同耦合的列，计算分波份额时保留独立的正负电荷分量。无效率相空间的 300,000 个事件按块积分，同一进程的一批模型共用结果。用解析梯度、解析 Hessian 和完整协方差传播误差。保持双精度、25 次初值、SciPy BFGS、maxiter=5000、gtol=0.001，取成功且 NLL 有限的最小值。每个新模型首个初值与原版核对 NLL 和梯度。适用范围为本项目固定线形、极坐标、六个自旋分量、单组数据的 phiss 配置。浮动线形、额外约束等应改用原版或重新验证。

快速版默认写出 `endpoints.json`。其中 `names` 对应训练变量顺序，每个 `starts` 条目含编号、成功标记、NLL、迭代数、优化器消息和 `values`。参数为优化器原始坐标，尚未做最终复数相位规范化。非有限值记作 null。该文件不包含逐起点份额或协方差。原版复核仍只提供原有产品。两端最佳解的选取规则不变。

```bash
# 独立运行。省略 --backend 时两个脚本仍默认原版
bash main_single.sh --backend fast --states-file config/States_phiss_fix.yaml --output-dir output_fast
bash main_combine.sh --backend fast --jobs-root jobs_fast --gpus 0
# 如需重新生成原版对照，在独立目录执行
bash main_combine.sh --backend tf_pwa --jobs-root jobs_reference
python -B fast_tf_pwa/validate.py --reference jobs_reference
python -B fast_tf_pwa/validate.py --reference jobs_reference --scan jobs_fast
# 离线单元测试与三候选流程测试，使用模拟拟合产品和模拟 HTTP 回答
python -B -m unittest discover -s tests -v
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
