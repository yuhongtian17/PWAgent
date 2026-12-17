# PWAgent | LLM-Guided Resonance Selection for Efficient Partial Wave Analysis

PWAgent 用于 J/ψ → φK⁺K⁻ 的分波分析。在 `pwa312/phiss_small/pwa/` 下执行 `bash main_pwagent.sh`，入口程序 `pwagent/system/inference.py` 调用 System、Teacher 和 Student 三个 Agent，完成初选、单态检查和增删态扫描。通过扫描后，最终的振幅模型保存在 `config/States_phiss_fix_best.yaml`。

## 推理过程概览

以下路径相对于 `pwa312/phiss_small/pwa/`。配置和记忆文件位于 `config/`，初选图表、`*.audit.json` 和 `*.guide.json` 位于 `config/audit/`，各拟合图位于对应模型的 `figure/`。

`rd` 是实际拟合批号，从 0 开始。下文中 `r` 表示刚完成、正在审阅的批号，`rd` 表示下一批的编号。单态模型序号 `i` 从 1 开始，写成四位数，如 `0001`。每启动一个新批次，System 先写计划，再执行拟合，完成评审后再更新流水和索引。复审、选优和 API 重试均不新增批号。

```text
Step (1) { 初始化
    Step (1.1) { [System]
        输入 main_pwagent.sh 的参数、States_phiss_all.yaml。
        输出候选编号表、rd、两阶段已用的补充选态批数。
        写入 States_phiss_trajectory.json、States_phiss_select.json。
        -----
        说明  新任务从 rd=0 开始。按原序将 kstp、kstm 共轭对合成一个编号，
              再接 kk 候选。当前共 11 对带电态和 15 个中性态，编号从 1 开始。
              续接任务先恢复已有计划及审阅记录，再进入对应步骤。
    }
}

Step (2) { single_init
    若已有 States_phiss_fix_init.yaml，则执行 Step (2.1)。
    否则依次执行 Step (2.2)、Step (2.3)。

    Step (2.1) { [Student]
        输入 States_phiss_fix_init.yaml、候选编号表。
        输出一个初始振幅模型，记录 method="copy_init" 及来源。
        -----
        说明  本地校验候选和共轭关系，不调用 GPT。随后进入 Step (2.4)。
    }
    Step (2.2) { [System]
        输入 config_phiss.yaml 中的样本配置、本地四动量和事件权重。
        输出 config/audit/initial_{N}.png，每组样本一张图。
        -----
        说明  在本地计算三个子系统的加权质量谱、误差和分箱 Dalitz 图。
              事件记录留在本地。
    }
    Step (2.3) { [Student]
        输入初选图表、候选编号表及 Resonances.yaml 中的共振态信息。
        输出一个非空的初始振幅模型及选择理由。
        写入 student_0.audit.json。
        -----
        说明  调用 GPT，结合质量谱、Dalitz 分布、物理知识与经验选态。
              不对各通道或总数设置配额。
    }
    Step (2.4) { [System]
        输入 Step (2.1) 或 Step (2.3) 得到的初始模型。
        输出 States_phiss_fix_0_0001.yaml、output_0/model_0001/。
        写入选态来源、拟合计划及模型索引。
        -----
        说明  用 fast_tf_pwa 做一次单态拟合，尝试 25 组随机初值。
              初选不占补充选态额度。令 r=0，进入 Step (3.1)。
    }
}

Step (3) { single_judge，默认最多补充选态 30 轮
    Step (3.1) { [Teacher]
        输入 output_{r}/ 下各模型的拟合产品、可用的数值对照。
        输出各模型的整体符合性、四项诊断、证据和单态判定。
        写入 output_{r}.audit.json。
        -----
        说明  调用 GPT。快速版首次判读屏蔽先前的判断和提案理由。
              若当前批为原版复核，另附匹配的快速版结果及差值。
    }
    Step (3.2) { [Teacher]
        输入本批新结果、全部历史单态记录、Student 的复审请求及有关拟合产品。
        输出每份历史记录的保留或重读决定、复审结果、分析、逐条建议及选优结果。
        写入 output_{r}.audit.json、output_{r}.guide.json。
        -----
        说明  首先逐页检查所有历史记录。即使本批均未通过，Teacher 也能主动
              重读历史模型的拟合产品，推翻原先的 fail 或 uncertain 结论。
              合并复审和本批判断后再选优。历史模型改判通过即可参与本轮晋级，
              不需要 Student 再次选中该模型。
    }
    Step (3.3) { [System]
        输入 Step (3.2) 的判断及已用补充批数。
        输出下一步动作，写入 States_phiss_trajectory.json 及模型索引。
        -----
        说明  按下列次序分流。
              verified  同一模型快速版和原版均通过，转 Step (4.1)。
              fallback  达到单态轮数上限，转 Step (3.7)。
              selected  有通过且尚未复核的快速结果，转 Step (3.4)。
              retry     尚可补充选态，转 Step (3.5)。
    }
    Step (3.4) { [System]
        输入 Teacher 选出的快速拟合 ID 和对应完整模型。
        输出 States_phiss_fix_{rd}_0001.yaml、output_{rd}/model_0001/。
        -----
        说明  使用原版 tf-pwa 独立拟合同一集合，记录快速版来源。
              令 r=rd，返回 Step (3.1)。若复核未通过，优先复核其他通过者。
    }
    Step (3.5) { [Student]
        输入 output_{r}.guide.json 对应的结构化记录、指定拟合产品及历史索引。
        输出逐条回应、共同诊断审查、可选复审请求及 1–27 个振幅模型。
        写入 student_{rd}.audit.json。
        -----
        说明  先独立复读证据，再结合建议决定接受、修订或驳回。
              优先验证接近通过且稳定性存疑的模型。检查跨阶段选态次数。
    }
    Step (3.6) { [System]
        输入 Step (3.5) 的模型、基准 ID 和增删编号。
        输出 States_phiss_fix_{rd}_{i}.yaml、output_{rd}/model_{i}/。
        写入本批提案、回应、议题审查和计数。
        -----
        说明  每个模型用 fast_tf_pwa 拟合。整批只占一轮单态补充选态。
              令 r=rd，返回 Step (3.1)。
    }
    Step (3.7) { [Teacher]
        输入截至本批所有具有有效收敛解的单态记录和复审信息。
        输出 choice，含来源 ID、完整模型和选优理由，写入本批 guide 和审计。
        -----
        说明  这是 Step (3.2) 在上限处执行的选优分支，无须再次审阅本批。
              优先通过或接近通过、精度与稳定性兼顾的模型。
              直接转 Step (4.1)，不追加原版单态复核，不改写其单态结论。
    }
}

Step (4) { combine_judge，默认最多补充选态 5 轮
    Step (4.1) { [System]
        输入 Step (3.3)、Step (3.7) 或 Step (4.7) 选定的模型及 States_phiss_all.yaml。
        输出 States_phiss_fix_{rd}_0001.yaml、jobs_{rd}/。
        写入扫描基准、来源、后端及扫描计划。
        -----
        说明  用 fast_tf_pwa 做一次增删态扫描。add 与 drop 各有一份基准。
              全部候选各增或删一次，当前为 26 个变体和 2 份基准。令 r=rd。
    }
    Step (4.2) { [Teacher]
        输入 jobs_{r}/ 的两份基准、全部变体拟合产品和相关历史证据。
        输出逐模型诊断、复审、逐态增删效应、扫描结论和建议。
        写入 jobs_{r}.audit.json、jobs_{r}.guide.json。
        -----
        说明  调用 GPT。先独立判读，再对照各自的基准分析显著性和不确定性。
              若为原版复核，附上对应快速扫描结果，解释改变的判定。
    }
    Step (4.3) { [System]
        输入扫描判定、--verify-scan 开关和综合阶段已用的补充批数。
        输出下一步动作，写入流水及模型索引。
        -----
        说明  快速扫描通过且未开启原版复核，转 Step (5.1)。
              快速扫描通过且开启原版复核，转 Step (4.4)。
              同一基准的两种扫描均通过，转 Step (5.1)。
              任一必要扫描未通过，仍有额度则转 Step (4.5)，否则转 Step (5.2)。
    }
    Step (4.4) { [System]
        输入通过快速扫描的基准集合、扫描目录 ID 和 States_phiss_all.yaml。
        输出同一基准的 States_phiss_fix_{rd}_0001.yaml、新的 jobs_{rd}/。
        -----
        说明  仅在开启 --verify-scan 时执行。使用原版 tf-pwa 做完整扫描，
              不覆盖快速结果。令 r=rd，返回 Step (4.2)。
    }
    Step (4.5) { [Student]
        输入 jobs_{r}.guide.json 对应的结构化记录、拟合产品和两阶段模型库。
        输出逐条回应、议题审查、可选复审请求及 1–27 个补充振幅模型。
        写入 student_{rd}.audit.json。
        -----
        说明  调用 GPT。对显著增态收益、不显著删态损失也须逐条回应。
              可采用已拟合过的扫描变体或历史单态模型作为提案基准。
    }
    Step (4.6) { [System]
        输入 Step (4.5) 提交的模型集合和编辑记录。
        输出 States_phiss_fix_{rd}_{i}.yaml、output_{rd}/model_{i}/。
        写入本批计划、回应及选态计数。
        -----
        说明  用 fast_tf_pwa 分别做单态拟合，计为一轮综合补充选态。令 r=rd。
    }
    Step (4.7) { [Teacher]
        输入 output_{r}/、两阶段全部有效拟合及复审记录、历次扫描意见。
        输出新模型诊断、复审、综合最优模型来源和选择理由。
        写入 output_{r}.audit.json、output_{r}.guide.json。
        -----
        说明  调用 GPT。初选、两阶段单态、扫描基准和变体均参加选优。
              优先考虑通过单态检查、综合指标较好的模型。
              回到 Step (4.1)，即使刚用完最后一轮补充额度也要完成扫描。
    }
}

Step (5) { 结束
    Step (5.1) { [System]
        输入通过所需扫描检查的基准振幅模型。
        输出 config/States_phiss_fix_best.yaml，写入本批 best 字段。
        -----
        说明  按候选顺序展开带电共轭对，保存三组共振态，正常退出。
    }
    Step (5.2) { [System]
        输入最后一次扫描未通过的结论及已用完的综合阶段额度。
        输出停止原因，保留流水、审计和拟合产品。
        -----
        说明  本次不生成最佳 YAML，可以复盘或从指定断点重新审阅。
    }
}
```

## 推理轨迹记录（记忆系统）

### 各记录文件的用途与查询方式

| 文件 | 作用 |
|---|---|
| `config/States_phiss_trajectory.json` | 版本 3 的权威流水，拟合前保存计划，完成审阅后记录提议、回应、判定、复审、配对来源及选优决定 |
| `config/States_phiss_select.json` | 从流水重建的查询索引，含 models、fits、student_selections、topics、student_reviews、matched_edits、objections、scans 和批次目录 |
| `config/audit/{output或jobs}_{rd}.guide.json` | 本批判断、证据、复审、建议及扫描效应或后续动作 |
| `config/audit/{student或output或jobs}_{rd}.audit.json` | 实际请求、原始回答、校验错误、重试、警告与最终校验结果，逐拟合步骤附比较对象及配对来源 |
| `config/States_phiss_fix_{rd}_{序号:04d}.yaml` | 各模型的输入，扫描只写基准 |
| `output_{rd}/model_0001/` 等 | 单态结果，含日志、最佳参数、误差矩阵、份额表、图及快速版的 endpoints.json |
| `jobs_{rd}/job_phiss_{add,drop}/` | 扫描清单和组合目录 |
| `backup_resume_{rd}/attempt_{id}/` | 显式回退或重新开始前保存的记录与相关结果 |

索引按排序后以逗号连接的候选编号查询。每个集合有历次 `fit_ids`、补充选态 `student_ids` 与 `student_count`、最近 AIC 和诊断、全部已见单项邻居。每个拟合 ID 可追溯后端、阶段、估计值、干涉、协方差、诊断和历次 `revisions`。按态汇总的配对比较使用各集合最近一次有记录的结果，缺少有效 AIC 的对照仅参与收敛计数。它用于选择下一批有区分力的对照，不能当作统计显著性。推理时传入精简目录、相关对照、分组代表、近期扫描和异议，避免反复拼接全量文字摘要。

```python
import json
from pathlib import Path

db = json.loads(Path("config/States_phiss_select.json").read_text(encoding="utf-8"))
model = db["models"].get("6,10,12,16,17,20")
if model:
    print(model["student_count"], model["one_edit"])
    for ident in model["fit_ids"]:
        fit = db["fits"][ident]
        print(ident, fit["aic"], fit["single_check"], fit["revisions"])
```

### 如何追溯一次选态

先在 `States_phiss_trajectory.json` 中按 `rounds[rd]` 找到批次，再按以下关系追溯。批次和模型标识分开记录，例如 `output_7/model_0002` 表示第 7 批的第 2 个单态拟合，`jobs_8/job_phiss_add/combo_0001` 表示第 8 批的第 1 个增态变体。

| 查询内容 | 字段和含义 |
|---|---|
| 谁安排了这次拟合 | `analysis_stage`、`kind`、`backend`、`selection.method` 标明阶段、单态或扫描、后端、来源类型。系统复用已有模型时由 `selection.source` 指向原记录 |
| 如何从旧模型得到新模型 | `models` 数组中每项的 `base` 和 `edit` 是提案基准与增删编号，`model` 是最终完整集合，`prior_count` 是本次提交前的 Student 补充选态次数 |
| Student 为什么这样选 | `selection.responses` 逐条对应建议，`reviews` 审查共同问题，`reopen` 提出重读请求，`rationale` 说明整批目的 |
| Teacher 当时如何判断 | `teacher.fits[fit_id]` 保存当时的判断，`history_screen` 记录单态阶段各页的保留与重读决定，`reassessments` 记录本批对旧结果的复审，`signal` 决定后续动作，`choice` 保存排序结果 |
| 现在的判定是否变化 | 索引 `fits[fit_id].revisions` 依次列出复审批号、原状态、触发原因、对照记录、改判字段及理由。索引显示最新判定，原批流水保留首次判定 |
| 哪些问题反复出现 | `topics` 汇总共同诊断和单项增删风险，`student_reviews`、`objections`、`scans` 保留历次审查、异议及扫描结论 |

### 共同诊断、历史复审和检索策略

- 同一通道、诊断和重叠质量区间，或同一组病态干涉波，若导致至少三个不同集合被拒，系统生成共同诊断议题。质量段要检查偏差的连续性、符号、相邻箱、权重、样本复用和其他投影的分辨能力。遇到多个分离低点时不能直接连成一个缺失结构。反复出现只能说明值得核查，不能自动判通过或失败。
- 单项增删配对按不同集合各取最近结果。同时显示 AIC、收敛及直接对照来源。加入某态后触发难收敛的配对数比不含该态时至少多两对，或至少三组有效配对均无 AIC 改善且有恶化时，也会生成议题。上述规则只安排审查，不改变物理判据。
- 每次 Student 提案须在 `reviews` 逐一审查所有议题，引用至少两份不同的示例记录，给出判断、依据、反证和对选态的影响。缺项会退回重答。Student 可以在 `reopen` 指定任意阶段的历史记录、另一份有价值的对照和理由。此前未核读的议题示例优先读取相应谱图、份额或起点摘要。
- **单态阶段每批先独立审阅新拟合，再由 Teacher 主动检查全部历史模型。** `screen_history` 每页最多放 48 份历史记录，覆盖初选、快速单态和原版复核。分页只控制单次请求长度。每份历史 ID 都要明确列入保留或重读，不按 AIC、增删距离、先前状态或 Student 是否提出异议过滤。初选后没有历史记录时跳过此步。
- Teacher 依据新证据指定需要复审的记录，不限三个。先前与本批诊断相同也可以重读。每个重读请求都要指出具体对照和理由，旧记录已用过的对照不能单独触发重复审查。筛查本身不改变标签。只有重新读取该模型保存的拟合产品，经 `reassess` 逐项说明改判理由后，才更新索引。复审没有额外拟合开销，不占 Student 额度。没有有效拟合解的记录无法改成通过，数值收敛判据仍然有效。
- 综合阶段保留针对性复审。优先处理 Student 定向请求及异议，结合相同集合或单项邻居提供的新证据，每批最多复审三个不同集合。两阶段若发现旧产品缺失或最优 NLL 不符，均停止以避免误用数据。
- 历史代表按完整模型去重，分别保留接近通过、数值稳定、待验证稳定性及低 AIC 的集合。另列直接对照、近期异议和扫描意见。`near_best` 和 `lower_failed` 统计距最佳成功值不超过 0.001 的成功起点及低于该值超过 0.001 的失败起点。仅用于排序与稳定性分析，未成功的终点不参与最优值选择。

例如某批新模型均未通过，但它们提供的对照推翻了初选模型的欠拟合判断。若初选模型经复审已满足全部单态条件且尚未达到轮数上限，它会直接与其他未复核的通过项一起参与排序。若被选中，System 按初选拟合 ID 进行原版复核。达到上限时，系统使用更新后的判定直接综合选优进入扫描。

已经完成的扫描仍按当时的证据留档。系统原版复核按快速来源 ID 配对，重审通过的原版必须有对应快速版通过才能在单态阶段提前晋级。

## 各个 Agent 功能说明

### System Agent

`pwagent/system/` 负责本地计算、状态转换和文件管理。

| 文件 | 功能 |
|---|---|
| `inference.py` | 解析参数，控制三阶段顺序、补充批数和可选原版复核，保存最终模型 |
| `charts.py` | 按 `dat_order` 合并四动量和权重，为初选生成三张质量谱和三张 Dalitz 分箱图组成的面板。质量谱误差为 √Σw² |
| `launch_fit.py` | 展开模型并调度快速或原版单态和扫描任务，检查产物是否齐全 |
| `history.py` | 从流水重建模型库，计算补充次数、单项对照、共同诊断和历史代表 |
| `resume.py` | 核验并恢复断点，回退时备份相关结果 |
| `json_writer.py` | 用临时文件及原子替换写入 JSON 和 YAML |
| `utils.py` | 候选编号、共轭展开、文件锁、API 请求和 JSON 解析 |

从 `config/States_phiss_all.yaml` 读取候选。按 kstp 原序将 p、m 共轭对合成一个编号，再接 kk 原序，从 1 开始。当前有 11 对 φK* 和 15 个 K⁺K⁻ 共振态。候选表 `candidate_ids` 明确列出编号和规范名，正负电荷配对展开后写入 YAML。

`--single_judge_max_rd` 和 `--combine_judge_max_rd` 只统计对应阶段的 Student 补充选态批数。初选拟合、扫描、复审和原版复核不占额度。单态上限为 0 时，初选评估后直接选优进入扫描。综合上限为 0 时，仅检查首次扫描和已启用的复核。按默认上限，最多进行 30 批单态补充选态、5 批综合补充选态和 6 次快速扫描。

### Teacher Agent

`pwagent/teacher/teacher_main.py` 负责逐项判读、历史复审、批总结和选优。`teacher_utils.py` 提取拟合产品及数值对照，核验扫描清单。`teacher_prompt.py` 定义请求任务，`teacher_api_validator.py` 校验回答和计算判定信号。

#### 单态拟合检查

单态通过要求拟合成功、整体符合，且四项诊断均为 `absent`。拟合失败、整体不符或任一项 `present` 则失败。无明确失败但有 `uncertain` 时保留待定。

| 诊断 | 判为 present 所需的证据 |
|---|---|
| 过拟合 | 能定位具体通道与质量段，并说明冗余结构及证据 |
| 欠拟合 | 能定位具体通道与质量段，并说明模型未描述好的结构及证据 |
| 严重病态干涉 | 能指出相消的已拟合共振态及带符号贡献，区分一般干涉和大组分病态相消 |
| 难以收敛 | 正阈值按实际未收敛比例判断。默认 25 次中至少 5 次失败就触发。非正阈值由 Teacher 判断 |

前三项没有定位到相应问题时明确给出 `absent`。只有实质性相反证据难以取舍时使用 `uncertain`，同时写出支持与反对证据。局部孤立负偏差、多个极小值、条件数较大或缺少竞争解份额本身不能作此依据。多解与物理解读风险写入摘要。提示词不设置固定的 pull、AIC、相关系数或份额判别线。

#### 增删态扫描检查

当前 26 个逻辑候选各生成一个增态或删态变体。add、drop 清单各有独立的 `combo_0000` 基准。System 核对清单覆盖范围、带电共轭配对及两份基准一致性。每个变体先做单态判定，再相对本组基准评价变化。结合全批增益分布、NLL、AIC、自由参数、投影、收敛和干涉综合判断。

| 操作 | significant | not_significant | 支持保留基准的结论 |
|---|---|---|---|
| 增态 | 显著优化 | 轻微优化、持平或恶化 | not_significant |
| 删态 | 显著恶化 | 轻微恶化、持平或优化 | significant |

- 只有多项证据方向相反且难以下结论时，才允许变体效应为 `uncertain`，必须列明双方证据。单态待定不直接决定变体效应。增态单态检查失败按未显著优化处理，删态单态检查失败按显著恶化处理。
- 两份基准都通过单态检查、所有确定项支持保留基准、待定项只占少数，扫描才通过。`states_thr > 0` 时分母为实际变体总数，不计两份基准。比例必须**严格小于**阈值。默认 26 态最多允许 5 个不确定，6 个即未通过。非正阈值采用 Teacher 返回的 `uncertain_is_minority`。
- 删除唯一候选后振幅为空。该组合记录为 `empty_amplitude`，单态失败，四项诊断不适用。它计入删态比较，无须运行优化器或调用 GPT 判断空模型。

默认只要求快速扫描通过。启用 `--verify-scan` 后，将快速版和原版的扫描成员按增删方向、组合 ID、候选集合及编辑配对。变体效应改变须解释 `change_reason`。两次扫描整体都通过视为结论一致，允许个别变体的标签不同。

#### 综合选优

Teacher 优先考虑通过单态检查的模型，同时权衡整体及局部拟合、收敛与最优解复现、干涉、复杂度和历次扫描异议。没有通过者时仍从有有效收敛解的模型中选出接近通过的候选。若完全没有有效解，则停止并报告原因。

单态未到上限时，只对尚未送原版复核的快速通过项进行晋级排序。单态到达上限后综合比较全部可用单态记录。综合阶段补充拟合完成后，两个阶段的单态和扫描结果一起参加排名。每次请求至多比较 48 条，规模更大时由 Teacher 分组提名，再比较各组优胜者。再次选择曾经扫描失败的基准时要说明新的证据。

### Student Agent

`pwagent/student/student_main.py` 负责初选、查档、回应及最终提案。`student_utils.py` 读取种子配置和允许查阅的拟合产品。`student_prompt.py` 说明各类任务。`student_api_validator.py` 校验观察记录、议题审查及提案。

- Teacher 的 `fit` 和 `compare` 建议给出已有拟合 ID、相对编辑、依据以及可读文件。Student 可采纳、修订或驳回。采纳拟合建议必须包含相应目标，采纳历史对照只需查档。没有列入建议的显著增态收益或不显著删态损失会由 System 补充供回应。
- 单次补充提交 1–27 个不同的非空模型，可以从任一已拟合的非空模型出发。正整数增态，负整数删态，空数组原样再试。按完整集合排序判重，禁止更换基准绕开计数。25 组随机初值构成一次拟合。
- **每个集合在 single_judge 和 combine_judge 共用两次 Student 补充选态额度**，提交前的 `student_count` 只能为 0 或 1。初选、扫描基准、扫描变体、原版复核和历史查档均不消耗额度。提交计划时即记录，未收敛仍占一次，断点补齐同一计划不会重复计数。已用完额度的拟合建议自动转为 `compare`。全局 `rd` 包括所有批次，独立于两阶段补充选态计数。
- 优先查档解释不稳定现象。确有必要时优先重复接近通过、但最优解难复现或收敛表现存疑的模型，说明要验证的问题。Student 可以查询已有产品，不能自行执行优化、改初值、重分箱或补算未保存的产品。

## GPT API 与校验器说明

### 独立请求与上下文

**任何 GPT 请求均不提交实验或相空间事件表、逐事件四动量和权重。** 图片仅使用分箱和投影产品，排除逐事件 Dalitz 散点图。拟合日志只提取起点编号、收敛状态、NLL 与统计量。拟合参数、份额、误差及优化器终点属于可供复读的分析产品。各请求会保存在本地审计目录，正式运行前请确认所选 API 可以接收这些派生资料。

每次 API 请求均独立构造一条 system 和一条 user 消息。仅按当前步骤引入结构化证据。初选只用候选信息和新图，Student 复读不带 Teacher 结论，快速首次判读不带历史标签，原版配对与复审显式引入此前评价，批总结、提案与选优使用各自需要的模型库、对照与摘要。审计文件不作为对话接续发送。

### 回答格式

两个提示词模块均提供英文指令和完整 JSON 示例，实际回答须使用当前请求的拟合 ID、文件路径和候选编号。

| 步骤 | 回答字段 |
|---|---|
| Teacher FIT / reassess | summary、broad_agreement、diagnostics、evidence、changes。质量问题定位到 channel、range_GeV 和 reason，干涉指定 waves 和 reason，不确定给出 for 和 against |
| Teacher HISTORY | summary、keep、reopen。keep 为维持原判的历史 ID 数组，reopen 以待重读的历史 ID 为键，逐项给出 compared_with 和 reason。两组互斥，合起来须覆盖本页全部 ID |
| Teacher SINGLE | summary 与 suggestions，建议含 action、base、edit、files、reason |
| Teacher SCAN | 另含 effects 和 uncertain_is_minority。effects 精确覆盖每个非基准 ID，填写 effect 和 reason，不确定时给出 conflict，原版改判时给出 change_reason |
| Teacher RANK | source 必须来自 eligible，并提供 rationale |
| Student INITIAL | edit、rationale |
| Student READ | observations 按精确路径给出观测文本 |
| Student PROPOSE | responses 逐条给出 decision、reason。reviews 按议题给出 fit_ids、decision、reason、counterevidence 与 implication。可选 reopen 至多三项，每项含 source、compare、reason。另有 rationale 和 models，模型含 base、edit、reason |

### 校验、警告和重试

每次请求先检查回答是否完整、可解析，再按任务校验字段、候选 ID、历史来源和证据。Student 提案必须覆盖全部建议及共同议题。扫描判定必须覆盖全部非基准 ID。复核和复审改变结论时须逐项解释，校验器按运行参数计算收敛与少数条件。达到 `--max_attempts` 后仍未通过则停止，具体错误和请求可在本批审计文件查阅。

Markdown 包裹、可识别的说明文字、尾逗号和冗余闭括号等可唯一解析的格式问题只报警。多值、重复键、非有限值、截断或关键字段错误会触发独立重试。仅在当步证据中增加结构化 `validation_errors` 和修正要求，保留校验通过的提案集合，不回放先前回答或聊天历史。

## Fast TF-PWA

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

原版 700 次中 10 次未收敛，快速版为 13 次。在默认 20% 阈值下，两者都只有增 K2(1770) 一项触发难以收敛。参数点上数值相符并不保证独立初值到达同一极小值，尤其是存在强干涉的模型。当前验证路径以本文的单态和扫描开关为准。原始 jobs 与临时验证目录已按要求清理，仅保留本节结果。

## 断点续接功能

从 `pwa312/phiss_small/pwa/` 目录执行以下命令。续跑请沿用原任务的配置、各阶段上限和原版扫描复核开关。

```bash
# 保留已完成的审阅，从末批未完成的环节继续
bash main_pwagent.sh --auto-resume

# 保留全局批号 0、1，重新审阅第 1 批后继续
bash main_pwagent.sh --resume 2

# 备份旧结果后重新开始
bash main_pwagent.sh --resume 0
```

`--auto-resume` 优先保留已完成的审阅并从流水重建索引。末批尚未完成时补齐缺失产品并重审该批。显式 `--resume N` 保留前 N 批，重新审阅 N−1，要求该批拟合完整。0 表示重新开始。文件锁避免并发写入。不要在续跑中改变物理输入、候选顺序或诊断阈值。

恢复时核对候选顺序、批号连续性、模型 YAML、补充选态次数以及原版和快速版的配对来源。已经产生完整拟合结果的任务会复用原产品。对需要回退的部分，系统在 `backup_resume_{rd}/attempt_{id}/` 保留原流水、索引、审计目录及回退位置之后的配置和结果。直接重新启动已有任务也会先备份。旧版流水不支持续接。

## 其他说明

### 运行环境与启动方式

在已安装本项目 tf-pwa 的 Linux 环境中运行。测试环境为 Python 3.12、TensorFlow 2.20、单张 RTX 4090。数据路径见 `config/config_phiss.yaml`，默认使用 `../dat` 中的 09 样本。安装及输入目录沿用 `/home/inituser/Workspace/pwa312/` 下的部署。

```bash
conda activate pwa312
cd /home/inituser/Workspace/pwa312/phiss_small/pwa
# 预先通过环境设置 PWA_API_KEY。不要把密钥写入源码或审计文件。
bash main_pwagent.sh
# 如需原版扫描复核，启动时改用以下命令
# bash main_pwagent.sh --verify-scan
```

| 选项 | 默认值 | 含义 |
|---|---|---|
| `--single_judge_max_rd` | 30 | 单态补充选态上限，允许 0–30 |
| `--combine_judge_max_rd` | 5 | 综合阶段补充选态上限，允许 0–5 |
| `--verify-scan` | 关闭 | 开启后，快速扫描通过还须在同一模型上通过原版扫描 |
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
| `--data-dir` | `../dat` | System 生成初选图表时读取的本地目录。拟合路径仍取 YAML |

机器上仅有一张卡时可省略 `--gpus`。多卡并行的单位是模型或扫描组合，每个进程独立绑定一张卡，在进程内复用积分矩阵。单个模型的 25 个初值依次优化。原版复核沿用原驱动。多卡分发代码已提供，本次只有单卡可实测。

### 结果解读

查看最后一批的 `teacher.signal`、`backend` 和 `best` 字段可以区分仅通过快速扫描和经过原版扫描复核的结果。单态阶段出现 `fallback` 只表示进入扫描时使用了上限选优规则。若扫描始终未通过，程序保留诊断和轨迹供复盘，不写未经扫描确认的最佳模型。
