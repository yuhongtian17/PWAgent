# PWAgent: Multi-Agent Collaboration for Efficient Partial Wave Analysis

PWAgent 用于 J/ψ → φK⁺K⁻ 的振幅模型搜索。在 `pwa312/phiss_small/pwa/` 下执行 `bash main_pwagent.sh`。运行结束时请同时查看 `config/States_phiss_fix_best.yaml` 和流水末批的 `teacher.signal`。只有 `pass` 表示通过了指定检查，`best_effort` 表示在搜索结束时选出的综合最优扫描基准。

## 推理过程概览

以下路径相对于 `pwa312/phiss_small/pwa/`。入口为 `pwagent/system/inference.py`。全局拟合批号 `rd` 从 0 开始，单态序号从 0001 开始。下文用 r 表示正在评审的批号。一次提案可以生成多个单态拟合，计为一批。复读、复审、排序与 API 重试不增加批号。`budget` 分开记录本阶段已用提案批数、上限和可再提案批数，不能用全局 `rd` 推断阶段是否结束。

Student 有两种独立任务，System 分开记录提案次数和扫描历史。

| 任务 | 发生阶段 | Student 输出 | System 执行 |
|---|---|---|---|
| 单态拟合提案 `propose_single_fits` | 无人工初始模型时的 single_init、single_judge、combine_judge 前半段 | `models`，每批 1 到 N+1 个不同模型，当前上限 27 | 对每个接受的模型做一次 25 初值单态拟合。三个阶段按完整模型集合合计最多提案两次 |
| 基准优先表 `rank_scan_baselines` | combine_judge 后半段 | `priority`，从未当过全态扫描基准的已有拟合模型中按剩余预算排序 | 只取表首做全态扫描，保留余表。排序和扫描均不扣单态提案额度 |

例如，一个模型即使已被 Student 提案两次，只要有可用解且未当过全态扫描基准，仍可进入优先表。仅作为扫描变体出现过的模型也可直接入表。无需为了进入优先表再做单态拟合。

```text
Step (1) { 初始化
    Step (1.1) { [System]
        输入 main_pwagent.sh 参数、config/States_phiss_all.yaml、可选的断点流水。
        输出候选编号、各阶段剩余提案批数和待处理批次。
        写入 config/States_phiss_trajectory.json、config/States_phiss_select.json。
        -----
        说明  kstp、kstm 的共轭对合并成一个逻辑编号，然后接 kk，编号从 1 开始。
              当前 11 对带电态和 15 个中性态，单批上限为候选总数加一，即 27。
              续接时按已保存的任务与决定进入对应步骤。
    }
}

Step (2) { single_init
    Step (2.1) { [System + GPT]
        输入 prior_knowledge/ 中的先验材料、候选表。
        输出有文件名与页码或分段位置的物理知识摘要。
        写入 config/memory/knowledge.json、config/audit/prior_*.audit.json。
        -----
        说明  新任务在初选前完成。没有文件时跳过文献解读。人工初始模型也执行本步。
              此后每次请求前，System 检查 prior_message/ 并更新重点留言板。
    }
    Step (2.2) { [System]
        输入 config/States_phiss_fix_init.yaml 或配置指定的事件文件与权重。
        输出人工初始模型，或 config/audit/initial_*.png。
        -----
        说明  有人工初始文件则按候选表整理为单个模型，跳到 Step (2.4)。
              否则在本地生成加权质量谱和分箱 Dalitz 图，任何阶段均不向 GPT 提交原始事件。
    }
    Step (2.3) { [Student]
        输入初选图表、候选编号、Resonances.yaml、先验知识及留言。
        输出 1 到 N+1 个不重复的非空模型（N 为候选总数）及逐项理由。
        写入 config/audit/student_0.audit.json。
        -----
        说明  结合物理知识、线形、量子数、反射和图中结构提出有区分力的初选。
              每个模型可包含任意非空候选子集。Student 初选计入每个集合的两次额度。
    }
    Step (2.4) { [System]
        输入初始模型列表。
        输出 config/States_phiss_fix_0_0001.yaml 等及 output_0/model_0001/ 等。
        -----
        说明  先记计划，后用 Fast TF-PWA 对每个模型拟合 25 组随机初值。
              取有限且成功收敛的最小 NLL 解。进入 Step (3.1)。
    }
}

Step (3) { single_judge
    Step (3.1) { [Teacher]
        输入上一批新拟合的图表及各自图例、起点、参数、份额、干涉和数值对照。
        输出各拟合的单态诊断、证据、通过情况。
        写入 config/audit/output_{r}.audit.json。
        -----
        说明  独立判断新拟合。原版复核要和被选中的快速拟合按模型与 ID 成对比较，
              对改变的诊断逐项说明原因。
    }
    Step (3.2) { [Teacher]
        输入新判断、模型历史库、Student 反馈和共同诊断议题。
        输出历史复审、逐条建议和单态候选排序。
        写入 config/audit/output_{r}.guide.json，更新历史索引与留言板。
        -----
        说明  分页检查所有历史拟合，包括 fail 和 uncertain。用新证据触发原记录复读，
              允许维持或推翻旧结论。优先处理接近通过且稳定性存疑的模型。
              已有快速和对应原版均通过的模型时，从中综合选优，进入 Step (4.1)。
              有尚待验证的快速通过项时，从中综合选优，执行 Step (3.3)。
              否则有剩余额度时执行 Step (3.4)。若已用尽额度，选出最优可用拟合，
              标为 fallback，进入 Step (4.1)。
    }
    Step (3.3) { [System]
        输入 Teacher 选出的快速通过项及源拟合 ID。
        输出同一模型的原版 TF-PWA 单态拟合结果。
        -----
        说明  仍用 25 个随机初值。返回 Step (3.1)。末批找到的通过项也必须复核。
              对相同的快速拟合记录不重复发起原版验证。
    }
    Step (3.4) { [Student]
        输入 Teacher 的建议、可复读文件、共同议题、历史节点和选态次数。
        输出逐条回应、议题复查、可选历史重读请求、1 到 N+1 个提案。
        写入 config/audit/student_{rd}.audit.json。
        -----
        说明  先独立复读，再接受、修订或驳回建议。以联合增删为主，兼顾单项对照和
              有依据的复拟。也可以从空集重新提出非空模型。
    }
    Step (3.5) { [System]
        输入 Student 提案。
        输出校验后的模型、快速拟合结果和有匹配基准时的单项增删显著性。
        -----
        说明  根据最终集合生成 model_id，并查找该模型所有 fit_id。已提案两次时警告并跳过该项。
              实际拟合的一批消耗一次 single_judge 额度，返回 Step (3.1)。
    }
}

Step (4) { combine_judge
    Step (4.1) { [System]
        输入单态阶段晋级的模型，或 Step (4.6) 中 Student 选出的新基准。
        输出 jobs_{rd}/job_phiss_add/、jobs_{rd}/job_phiss_drop/ 及各态显著性。
        -----
        说明  Fast TF-PWA 在两个方向独立拟合 combo_0000 和各自的变体。
              每个逻辑态恰有一次增态或删态检验。变体只和本组、本后端的基准比较。
              每个变体的 fit.log 与 significance.json 记录 σ 或待复核原因。
    }
    Step (4.2) { [Teacher + System]
        输入两份基准、全部变体、对应 σ、收敛诊断、投影及历次扫描证据。
        输出两侧计数、逐态结论、需重点考察的修改、复审意见和选态建议。
        写入 config/audit/jobs_{r}.audit.json、jobs_{r}.guide.json。
        -----
        说明  Teacher 做单态检查并判断变体的其他证据是否明显改善。System 按下表
              定量分类，分别计算两侧不确定比例。两份基准必须均通过单态检查。
              Teacher 再根据 System 给出的逐态方向与未通过原因，单独生成分析和建议。
              达到快速通过标准且启用原版验证时执行 Step (4.3)。
              已严格通过或本轮扫描后额度用尽时进入 Step (5)，否则执行 Step (4.4)。
    }
    Step (4.3) { [System + Teacher]
        输入待验证的快速扫描 ID、基准集合及逐项对照。
        输出新的原版扫描批次和配对检查结果。
        -----
        说明  原版 TF-PWA 完整重做两个方向，按相同规则执行 Step (4.2)。
              只有同一基准两次均通过才算严格通过。复核不占 Student 额度。
    }
    Step (4.4) { [Student + System]
        输入扫描建议、历史证据、重点留言和未解决的对照问题。
        输出逐条回应、补充模型及其 Fast TF-PWA 单态结果。
        -----
        说明  采用 Step (3.4) 和 (3.5) 的提案校验及拟合方式，消耗一次
              combine_judge 额度。仅为检验新组合或解决具体拟合疑问提案。
              对已有结果的 compare 建议可以直接回应，留待 Step (4.6) 排序。
    }
    Step (4.5) { [Teacher]
        输入补充拟合、历史基准、先前扫描矛盾和新对照。
        输出新拟合判断、历史复审结果和对已有节点的比较建议。
        -----
        说明  若旧基准经复审满足通过条件，按验证开关进入 Step (4.3) 或 Step (5)。
              复审不能改写已经测得的 σ。Teacher 根据同一 model_id 下的拟合证据给出比较建议，
              后半段不再要求单态拟合，不决定扫描顺序。
    }
    Step (4.6) { [Student + System]
        输入两阶段所有可用历史拟合、最新建议和已经扫描过的基准集合。
        输出 Student 排定的基准优先表、逐条回应、调整理由和 System 取出的表首。
        写入 config/audit/baseline_{rd}.audit.json。
        -----
        说明  仅接受已成功拟合、未当过全态扫描基准的非空集合，含历史扫描变体。
              System 按集合去重，提供单态判断、显著性证据、历史问题和上一轮余表。
              Student 第一次建表，以后结合新证据增删或调序，每次提交由 model_id 和理由构成的完整表。
              System 校验后计算变更，移出首项并保存余表。只扫描首项，返回 Step (4.1)。
              末次提案仍有一次扫描机会。原版配对验证不从表中再取一项。
    }
}

Step (5) { 选优与结束
    Step (5.1) { [Teacher + System]
        输入所有扫描基准的最新检查结果、原版验证状态和历史证据。
        输出 config/States_phiss_fix_best.yaml 和最终选择理由。
        -----
        说明  有多个严格通过项时只在通过项中选优。到上限仍没有严格通过项时，
              在有可用拟合结果的已扫描基准中综合选优，明确标记 best_effort。
              以 teacher.choice.source 定位获选基准，即使它来自历史批次。
              若没有任何可用基准，则报错，不能凭空生成拟合结论。
    }
}
```

## 推理轨迹记录（记忆系统）

### 四级记忆

| 级别 | 内容 | 使用方式 |
|---|---|---|
| I 先验知识库 | `prior_knowledge/`、`config/memory/knowledge.json` | 初选前按来源提炼文献结论、局限和页码，后续独立请求引用摘要 |
| II 完整记录 | `config/audit/*.audit.json`、各 output 和 jobs 中的模型输入与原始拟合产品 | 保留实际请求、图像、回答、失败尝试、校验和拟合证据，供定向复读 |
| III 轨迹摘要和结构化历史库 | 批次 guide、trajectory、select | 按批号、模型集合、拟合 ID、单项对照、扫描与复审查询 |
| IV 重点留言板 | `prior_message/`、`config/memory/board.json` | 人工意见优先，集中保存 Teacher 指导和 Student 回应、异议、建议与决策 |

两个输入目录均在 `main_pwagent.sh` 旁，可省略。先验支持 PDF、PNG、JPEG、WebP 和 UTF-8 文本。PDF 由 Poppler 的 `pdfinfo` 与 `pdftoppm` 按每组最多四页渲染，保留公式和图。文本每段最多 16000 字符。每段独立请求，已经完成的段落可续用。人工意见推荐使用 UTF-8 的 txt、md，也支持可由 `pdftotext` 提取文本的 PDF。只放允许发送给所选 API 的先验文献和意见，不要放事件表、个人凭据或其他无关文件。

每次发送请求前，包括校验重试，按文件名（含扩展名，不含子目录）查找新增意见。每个文件名只读一次，内容留在留言板。已经读取 1.txt 和 2.txt 后，修改内容、删除后重建或在子目录放置同名文件都不会重读。补充或更正请使用新文件名。续接同一任务保留已读记录，重新开始建立新的记忆。人工意见不能修改数值、校验器或流程约束。人工意见在本次运行中持续有效。Agent 留言有明确的生效和归档时间。Teacher 给下一轮的指导在等候提案或排序时生效，通过本批 guide 交给 Student，计划落盘后归档。Student 反馈在计划提交后生效，只发给该批 Teacher 汇总请求，审阅完成即归档。独立读图、初判和逐态比较不接收双方的主观留言。归档内容仍可从流水查阅。

### 各记录文件的用途与查询方式

| 文件 | 作用 |
|---|---|
| `config/States_phiss_trajectory.json` | 版本 6 的权威流水，拟合前保存计划，完成审阅后记录提议、回应、判定、复审、配对来源及选优决定 |
| `config/States_phiss_select.json` | 从流水重建的查询索引，含 models、fits、scanned_models、student_selections、topics、topic_lifecycle、student_reviews、matched_edits、objections、scans、pending_baselines 和批次目录 |
| `config/audit/{output或jobs}_{rd}.guide.json` | 本批判断、证据、复审、建议及扫描效应或后续动作 |
| `config/audit/{prior或student或baseline或output或jobs}_{rd}.audit.json` | 实际请求、原始回答、校验错误、重试、警告与最终校验结果，逐拟合步骤附比较对象及配对来源 |
| `config/States_phiss_fix_{rd}_{序号:04d}.yaml` | 各模型的输入，扫描只写基准 |
| `output_{rd}/model_0001/` 等 | 单态结果，含日志、最佳参数、误差矩阵、份额表、图及快速版的 endpoints.json |
| `jobs_{rd}/job_phiss_{add,drop}/` | 扫描清单和组合目录 |
| `backup_resume_{rd}/attempt_{id}/` | 显式回退或重新开始前保存的记录与相关结果 |

### 模型、拟合和扫描的对应关系

| 标识 | 示例 | 查询内容 |
|---|---|---|
| `model_id` | `M1-3-7` | 在固定的候选表下，将非空逻辑态集合按编号升序连接。共轭对共用一个编号。同一集合不因拟合批号、后端、初值、AIC 或复审结论改变而更换标识 |
| `fit_id` | `output_3/model_0002`、`jobs_4/job_phiss_drop/combo_0003` | 单次拟合目录，对应一份拟合结果及其单态判断、复审、起点统计和数值证据 |
| `scan_id` | `jobs_4` | 一次完整扫描，包含两份独立的基准拟合和全部增删变体。变体通过 `baseline_model_id` 指回该轮基准 |

System 从流水重建 `History`。Teacher 和 Student 使用相同的 `model_index`。每个模型只有一个目录项，`fit_ids` 合并列出单态提案、原版复核、两侧基准和增删变体中该集合的全部记录。各次拟合的参数、诊断及条件显著性分别保存。单态拟合来源由 `origin` 标明，`by_operation` 按 single、baseline、add、drop 分组。删除最后一个态得到的空振幅仅作为扫描证据，不能入表。

- `models[model_id]` 包含逻辑态编号 `model`、提案记录 `student_ids` 和次数 `student_count`、已做基准的 `scan_ids`、能否入表 `eligible_baseline` 及相差一态的邻居 `one_edit`。拟合计划落盘时先登记已提交的提案和基准，审阅完成再挂接实际记录。
- `fits[fit_id].model_id` 可反查同一模型的全部拟合。`reference_fit_id` 选取一份记录展示指标，优先有可用解、单态通过和诊断较好的拟合。同等条件下比较 AIC，排序时保留八位小数以免极小数值差改变展示顺序，随后比较失败起点数和接近最优解的起点数。原始数值和显著性计算保持不变。
- `History.resolve_fit(ref)` 接受模型 ID 或精确拟合 ID。前者返回当前参考记录，后者保留指定记录。`History.resolve_model(ref)` 返回所属模型。`History.unscanned()` 只返回有可用拟合且未作为全态扫描基准的模型，以模型 ID 为键。Student 已用提案次数不影响此查询。

按态汇总的配对比较限定在同一后端，优先采用 Fast TF-PWA，使用各集合最近的有效解。它用于选择下一批有区分力的对照，不能当作统计显著性。推理时传入精简目录、相关对照、分组代表、扫描方向和当批异议，避免反复拼接全量文字摘要。

```python
import json
from pathlib import Path

db = json.loads(Path("config/States_phiss_select.json").read_text(encoding="utf-8"))
# 从任意一条非空拟合记录查找同模型的单态和扫描证据
mid = next((f["model_id"] for f in db["fits"].values() if f["model_id"]), None)
model = db["models"].get(mid)
if model:
    print(mid, model["student_count"], model["scan_ids"], model["by_operation"])
    for ident in model["fit_ids"]:
        fit = db["fits"][ident]
        assert fit["model_id"] == mid
        print(ident, fit["operation"], fit["aic"], fit["single_check"], fit.get("significance"))
for item in db["pending_baselines"]:
    print(item["model_id"], db["models"][item["model_id"]]["fit_ids"])
```

### 如何追溯一次选态

先在 `States_phiss_trajectory.json` 中按 `rounds[rd]` 找到批次，再按以下关系追溯。批次和模型标识分开记录，例如 `output_7/model_0002` 表示第 7 批的第 2 个单态拟合，`jobs_8/job_phiss_add/combo_0001` 表示第 8 批的第 1 个增态变体。

| 查询内容 | 字段和含义 |
|---|---|
| 谁安排了这次拟合 | `analysis_stage`、`kind`、`backend`、`selection.method` 标明阶段、单态或扫描、后端、来源类型。`student_proposals` 表示单态提案，`student_baseline` 表示基准排序。原版验证由 `selection.source` 指向对应快速记录 |
| 如何从旧模型得到新模型 | 单态补充提案用 `base_model_id` 和 `base` 保存起始模型及具体拟合 ID，`edit` 为相对增删编号。`model_id` 和 `model` 表示最终集合，`prior_fit_ids` 和 `prior_count` 分别表示其历史记录和已用提案次数 |
| Student 为什么这样选 | `selection.responses` 逐条对应建议，`reviews` 审查共同问题，`reopen` 提出重读请求，`rationale` 说明整批目的 |
| 下一次优先检查什么 | 全态扫描批次的 `selection.priority` 保存完整优先表，`selection.model_id` 是移出并扫描的首项，`reference_fit_id` 给出当时的参考证据，`remaining` 保存余表。索引 `pending_baselines` 给出最近余表，`changes` 按模型集合列出从上次余表到本次完整表的旧、新名次，null 表示当时不在表内 |
| Teacher 当时如何判断 | `teacher.fits[fit_id]` 保存当时的判断，`history_screen` 记录单态阶段各页的保留与重读决定，`reassessments` 记录本批对旧结果的复审，`signal` 决定后续动作，`choice` 保存排序结果 |
| 现在的判定是否变化 | 索引 `fits[fit_id].revisions` 依次列出复审批号、原状态、触发原因、对照记录、改判字段及理由。索引显示最新判定，原批流水保留首次判定 |
| 哪些问题反复出现 | `topics` 汇总共同诊断和单项增删风险，`student_reviews`、`objections`、`scans` 保留历次审查、异议及扫描结论 |

### 共同诊断、历史复审和检索策略

- 同一通道、诊断和重叠质量区间，或同一组病态干涉波，若导致至少三个不同集合被拒，系统生成共同诊断议题。质量段要检查偏差的连续性、符号、相邻箱、权重、样本复用和其他投影的分辨能力。遇到多个分离低点时不能直接连成一个缺失结构。反复出现只能说明值得核查，不能自动判通过或失败。
- 单项增删配对按不同集合各取同后端最近有效结果。同时显示 AIC、收敛及直接对照来源。加入某态后触发难收敛的配对数比不含该态时至少多两对，或至少三组有效配对均无 AIC 改善且有恶化时，也会生成议题。上述规则只安排审查，不改变物理判据。
- Student 提案时在 `reviews` 逐一审查当前 `guide.topics`，给出判断、依据、反证和对选态的影响。共同诊断引用 `members` 中至少两个不同模型的记录。稳定性和参数成本议题使用 `evidence_pairs` 中完整的一对，顺序不限。也可以引用多组中受影响的记录，System 分别补齐各自的对照。不能把不匹配的两侧当成一对。示例只作推荐。Student 可以在 `reopen` 指定任意阶段的历史记录、另一份有价值的对照和理由。此前未核读的议题示例优先读取相应谱图、份额或起点摘要。
- `topic_lifecycle` 标记活动、已审查和已退出的议题。审查过的同版本议题停止追问，即使当时判断为 unresolved。相关集合、有效配对或复审证据变化时重新计算版本。消失的活动议题归档，误抄的旧议题只警告并忽略。后半程基准排序只需回应当批建议。
- **单态阶段每批先独立审阅新拟合，再由 Teacher 主动检查全部历史模型。** `screen_history` 每页最多放 48 份历史记录，覆盖初选、快速单态和原版复核。分页只控制单次请求长度。Teacher 仅提交需要重读的 ID，System 把其余 ID 列入保留，不按 AIC、增删距离、先前状态或 Student 是否提出异议过滤。初选后没有历史记录时跳过此步。
- Teacher 依据新证据指定需要复审的记录，不限三个。先前与本批诊断相同也可以重读。每个重读请求都要指出具体对照和理由，旧记录已用过的对照不能单独触发重复审查。筛查本身不改变标签。只有重新读取该模型保存的拟合产品，经 `reassess` 逐项说明改判理由后，才更新索引。复审没有额外拟合开销，不占 Student 额度。没有有效拟合解的记录无法改成通过，数值收敛判据仍然有效。
- 综合阶段分页检查历史基准和 Student 定向请求，另结合相同集合或单项邻居提供的新证据，每批补充复读最多三个不同集合。两阶段若发现旧产品缺失或最优 NLL 不符，均停止以避免误用数据。
- 历史代表按完整模型去重，分别保留接近通过、数值稳定、待验证稳定性及低 AIC 的集合。另列直接对照、当批异议和扫描意见。`near_best` 和 `lower_failed` 统计距最佳成功值不超过 0.001 的成功起点及低于该值超过 0.001 的失败起点。仅用于排序与稳定性分析，未成功的终点不参与最优值选择。

历史复审保留原始批次。当前的 `scan_status` 显示每次扫描在最新证据下的两侧计数及其原版配对。更正视觉解释的 `scan_rechecks` 必须指向新拟合中的成功对照，改判会记录在 `updated_effects` 和模型库中。一个已扫描的基准可以通过复审晋级，不必再次用快速版做全态扫描。

## 各个 Agent 功能说明

### System Agent

- 检查候选与共轭配对，按排序后的完整逻辑态集合去重，准备两套拟合后端共用的 YAML 和清单。每个模型用 25 次随机初值，最优成功解给出 NLL 和自由实参数数目 Ndf。
- 读入分箱图和拟合产品，计算收敛诊断、AIC、局部 σ、比较关系和分组通过条件。保存数值、Teacher 主观判断、System 派生标签及各自来源。
- 校验 Student 额度、扫描基准和原版验证配对。批次开始前写计划，结束后写审阅与索引。默认两阶段最多 30 和 10 批补充提案。人工或 GPT 初选、复审、排序、扫描、原版复核均不消耗批数。
- `main_combine.sh` 和智能体内部扫描调用同一显著性模块。前者可用 `--backend tf_pwa` 或 `--backend fast`，后者按阶段和验证开关选择后端。单项增删提案有同后端的拟合节点时也计算 σ，多项联合修改不拆分归因。

#### 局部显著性

记不含目标态的模型为 0，包含目标态的模型为 1，每个模型的其他自由参数均重拟合。增态时 0 为本组基准，删态时 1 为本组基准。采用原版 TF-PWA 的双侧高斯换算。

```text
delta_nll = NLL_0 − NLL_1
delta_ndf = Ndf_1 − Ndf_0
q = 2 × delta_nll
p = chi2.sf(q, delta_ndf)
sigma = norm.isf(p / 2)
```

原版调用 `tf_pwa.significance.significance`，快速版用等价的 SciPy 计算。先检查变化方向，不取反向 NLL 差的绝对值。NLL 相等且自由度差有效时为零。极小尾概率下使用对数尾部计算。空振幅、无可靠成功解、反向 NLL 差、自由度差非正或非有限结果均不作显著性声明。日志打印原因，JSON 中 `sigma` 为 null。另在每个扫描方向的根目录写 `significance.json`。独立脚本和智能体共用以下日志格式，两个方向分别列出各自的基准。cvg 是该次拟合中成功且 NLL 有限的起点数与预期数，无起点记录时为 n/a。

```text
combo_0000 [baseline] fast drop NLL=-100.0 Ndf=12 cvg=25/25
combo_0001 [significance] fast drop X delta_NLL=16.0 delta_Ndf=2 sigma=5.30522326σ cvg=24/25
```

这里的 σ 是依赖当前基准和卡方近似的名义局部显著性。没有对多轮选模进行全局显著性修正，sWeight、参数可辨识性与真实零假设分布仍需在正式物理分析中另行校准。

### Teacher Agent

#### 单态拟合检查

| 项目 | 判定依据 |
|---|---|
| 整体符合 | 有有效成功解，且质量、角分布、Dalitz 投影整体描述合理 |
| 过拟合 | 能定位到冗余结构追随涨落的通道和质量段，有合理的对照或形状证据 |
| 欠拟合 | 能定位到未描述的真实结构，结合相邻箱、偏差符号、反射和分辨率检查 |
| 严重病态干涉 | 能指明具体干涉波和异常抵消证据。正常相干干涉或单个小份额不足以定性 |
| 难以收敛 | `--uncvg_thr > 0` 时，未收敛比例大于等于该值即为 present。默认 25 个起点中至少 5 个失败触发。非正时由 Teacher 根据起点结果判断 |

整体符合且四项诊断均为 absent 才通过。证据能定位问题时用 present，不能定位时用 absent。只有多项证据确实相互矛盾且无法消解时用 uncertain，并给出正反证据。多个极小值、远离最优值的收敛解或协方差病态是稳定性线索，不能单独证明过拟合、欠拟合或严重干涉。数值收敛判定由 System 执行，提示词不设置主观诊断的数值边界。

#### 增删态扫描检查

Teacher 对每个变体判断相对同组基准是否存在其他证据支持的**明显优化**，例如相互印证的谱形改善或病态抵消得到解决。仅有微小波动或 NLL 变动不足以成立。System 先检查 σ 是否可靠，再用未舍入数值按下表判定。记删态阈值为 D，增态阈值为 A。

| 方向 | σ 条件 | 其他条件 | 结论 | 下轮倾向 |
|---|---|---|---|---|
| 删态 | σ > D | 删除后没有明显优化 | 显著 | 保留 |
| 删态 | σ > D | 删除后有明显优化 | 不确定 | 结合其他模型和证据 |
| 删态 | σ ≤ D | 删除后难以收敛 | 不确定 | 保留 |
| 删态 | σ ≤ D | 删除后收敛 | 不显著 | 删除 |
| 删态 | 无可靠值 | 任意 | 待复核 | 删除 |
| 增态 | σ ≤ A | 增加后没有明显优化 | 不显著 | 排除 |
| 增态 | σ ≤ A | 增加后有明显优化 | 不确定 | 结合其他模型和证据 |
| 增态 | σ > A | 增加后难以收敛 | 不确定 | 排除 |
| 增态 | σ > A | 增加后收敛 | 显著 | 增加 |
| 增态 | 无可靠值 | 任意 | 待复核 | 排除 |

- 两份基准必须都通过单态检查。删态只允许显著和不确定，增态只允许不显著和不确定。变体的单态失败不会自动改写 σ。需要依据收敛性判别而其诊断仍为 uncertain 时，暂列不确定。
- 各侧用本方向的不确定数量除以该方向全部变体数，比例必须**严格小于**各自上限。无候选的方向视为满足条件。待复核阻止严格通过，不能计入不确定名额。
- 默认 D=3、A=5，两侧比例上限均为 0.2。例如删 10 态时最多 1 项不确定，增 16 态时最多 3 项不确定。正好 3σ 的删态属于低侧，正好 5σ 的增态也属于低侧。
- 同一态在不同振幅组合中可能有不同贡献。删态不显著或增态显著会成为优先对照项，不能直接推导出必须删除或加入。Teacher 可基于新的成功对照更正过去认为存在的明显改善，System 重新计算历史扫描结论，保留原记录。
- **选优依次考虑单态通过、定量显著性、解决或部分解决历史扫描问题、其他证据。** 最后一项包括收敛、多解稳定性、干涉、NLL、Ndf、AIC、可用的 χ²/Nbins、谱图及 Dalitz 图。显著删态支持保留，不能据此判基准失败。System 的 `blockers` 分别列出未过单态的基准、弱删态、强增态、待复核项和不确定比例超限的方向。达到上限时同样检查本批是否已有严格通过项。原版验证不通过不能标记为严格通过。

### Student Agent

1. 根据候选信息、先验、图表和留言初选，或读取用户给定的初始模型。初选没有每个通道的波数配额。
2. 在每个独立读图请求中查看同模型的图例。复读可用的起点摘要、终点参数、份额和误差产品。逐条接受、修订或驳回 Teacher 建议，并给出有依据的回复。
3. 从两阶段历史模型库找出较优参考节点。节点本身不占提案名额。优先联合增删，安排部分单项增删检验和有明确理由的再次拟合。必要时用 `base="new"` 从空集重新构造。
4. 每个 Student 提案批次包含 1 到 N+1 个不同的非空集合，N 为实际逻辑候选数。GPT 初选与两阶段提案共享每个集合两次的上限，人工初值、原版复核、扫描基准和变体不计。已提案两次的集合只警告并跳过，不写入历史库、不提交拟合。如果整批都被跳过，要求补充可执行提案。原始回答仍保留在完整审计记录中。
5. 综合阶段后半程由 Student 对全部合格集合一次排序。相同集合的多次拟合共用一个位置，System 选取可用记录中单态结论和诊断较优的代表。已做过全态扫描的集合全部排除，原版配对验证例外。历史复审按页阅读，基准排序和 Teacher 选优均不再分页提名。

#### 基准优先表

- 第 k 次综合补充提案完成后，`required_length = min(合格集合数, combine_judge_max_rd − k + 1)`，k 从 1 开始。默认依次为 10、9、…、1。初始快速扫描不消耗此预算。合格集合不足时按实数填写，无合格集合时不生成空扫描。
- System 给出 `eligible`、`previous`、`passing_slots` 和 `scan_guidance`。前 `passing_slots` 位必须由单态通过者占据。各候选的 `probes` 以该候选为基准说明已见单项增删的方向、σ、支持情况和测量来源。反向使用变体记录时按新方向的阈值理解。不同基准的 σ 不相加，也不替代新扫描。
- `joint_test` 表示把一轮中倾向增删的改动联合起来得到的候选，附已有拟合 ID。`closest_scan` 列出接近的扫描、已解决的波和仍有差异的波。Student 比较联合修改、局部修复与其他物理解释。上一轮余表只存模型 ID 和理由。模型有新拟合时仍用原 ID 参与排序，最新参考记录和其他尝试分别见 `reference_fit_id` 和 `other_fits`。即使不改顺序也要给出依据。
- GPT 输出完整有序表和理由，System 核对长度、来源、通过者优先及去重，维护变化记录并提交表首。同一模型重复时保留首次有效名次，重试时优先保留已锁定项。已扫描、重复、未知或不满足通过者优先要求的名次需修正，同时重写受影响的解释。过长列表按预算保留前列并警告，过短列表补问缺位。

## GPT API 与校验器说明

### 独立请求与上下文

**任何 GPT 请求均不提交实验或相空间事件表、逐事件四动量和权重。** 实验数据图仅使用分箱和投影产品，排除逐事件 Dalitz 散点图。拟合日志只提取起点编号、收敛状态、NLL 与统计量。拟合参数、份额、误差及优化器终点属于可供复读的分析产品。各请求会保存在本地审计目录，正式运行前请确认所选 API 可以接收这些派生资料。

每次 API 请求均独立构造一条 system 和一条 user 消息。仅按当前步骤引入结构化证据。初选用候选信息和新图，所有步骤均可接收先验和已读人工意见，Student 复读不带 Teacher 结论，快速首次判读不带历史标签，原版配对与复审显式引入此前评价，批总结、提案与选优使用各自需要的模型库、对照与摘要。审计文件不作为对话接续发送。每次实际发出请求前打印带时区的时间戳和 `Calling MLLM (步骤及拟合或批次标识) ...`，重试也打印。

Teacher 与 Student 使用同一份来自拟合历史的产品白名单。`file_catalog` 把具有相同产品的拟合 ID 归为一组，`fits` 列出 ID，`products` 列出相对路径。建议可写同组的完整路径或相对 base 的产品名。无效引用只警告并过滤，保留建议和有效引用。Student 按需复用同次任务已读产品的独立观测，并为每批谱图附上对应图例。

### 回答格式

两个提示词模块均提供英文指令和完整 JSON 示例，实际回答须使用当前请求的拟合 ID、文件路径和候选编号。

| 步骤 | 回答字段 |
|---|---|
| 先验解读 | summary，非空文本，注明证据及来源 |
| Teacher FIT / reassess | summary、broad_agreement、diagnostics、evidence、changes。质量问题定位到 channel、range_GeV 和 reason，干涉指定 waves 和 reason，不确定给出 for 和 against |
| Teacher HISTORY | summary、reopen。以待重读的历史 ID 为键，逐项给出 compared_with 和 reason。System 自动补全 keep |
| Teacher SINGLE / SCAN_GUIDE / POST | summary 与 suggestions，建议含 action、base、edit、files、reason。POST 只允许 compare 和空 edit，按 model_id 汇总多条拟合证据。可选 scan_rechecks 按历史冲突 ID 给出 clear_improvement、control、reason |
| Teacher SCAN | 仅返回 effects，精确覆盖每个非基准 ID，给出 clear_improvement（布尔值）和 reason，原版改判时给出 change_reason。System 计算 effect、preference 和 blockers，交给 SCAN_GUIDE |
| Teacher RANK | source 必须为本次 eligible 中的具体拟合 ID 或扫描 ID，并提供 rationale |
| Student INITIAL | models（每项 edit、reason）、rationale |
| Student READ | observations 按精确路径给出观测文本 |
| Student PROPOSE | responses 逐条给出 decision、reason。reviews 按议题给出 fit_ids、decision、reason、counterevidence 与 implication。可选 reopen 至多三项，每项含 source、compare、reason。另有 rationale 和 models，模型含 base、edit、reason。base 可用模型 ID、具体拟合 ID 或 new |
| Student BASELINE | priority 数组（每项为 model_id、reason）、rationale 和逐条 responses（decision、reason） |

以下两个合法示例分别表示补充单态拟合和基准排序。假设本批无建议及共同议题，两个排序候选均有可用拟合，剩余预算为 2。

```json
{"models":[{"base":"M1-3","edit":[-3,2],"reason":"Test the competing pair after removing the weak component."}],"responses":{},"reviews":{},"reopen":[],"rationale":"Compare a joint edit with the existing control."}
```

```json
{"priority":[{"model_id":"M1-2","reason":"The passing branch resolves the earlier weak drop."},{"model_id":"M1-3","reason":"Keep the stable fit as a comparison."}],"responses":{},"rationale":"Promote the newly tested repair and retain the prior alternative."}
```

### 校验、警告和重试

每次请求先检查回答是否完整、可解析，再按任务校验字段、候选 ID、历史来源和证据。Student 提案必须覆盖全部建议及共同议题。扫描判定必须覆盖全部非基准 ID。复核和复审改变结论时须逐项解释，校验器按运行参数计算收敛和分组比例。达到 `--max_attempts` 后仍未通过则停止，具体错误和请求可在本批审计文件查阅。

Markdown 包裹、可识别的说明文字、尾逗号和冗余闭括号等可唯一解析的格式问题只报警。优先表误填了能够唯一识别的拟合 ID 时，先警告并映射到所属模型，再按集合检查资格和重复。

同一事项的字段校验失败时，System 保留已通过的模型、诊断、建议、扫描证据和排序项。下一次独立请求携带 `validation_errors`、`locked_draft` 及按编号列出的 `repair_fields`，只需返回替换值。例如仅缺第一条理由时可回答 `{"repairs":{"1":"The matched control resolves the excess."}}`。System 只合并指定位置，重新检查跨字段约束。即使重发整个对象也不能覆盖已接受的字段。被截断的 JSON 可保留已完整解析并校验的部分。多值、重复键、非有限值或没有可恢复内容时要求重新提供该事项的回答。

优先表重试会指出原始值、所属模型、冲突名次或已用扫描记录。`repair_fields` 的 `rank` 从 1 开始，`path` 中数组下标从 0 开始。`choose_from` 指向 `repair_options` 的可用集合，排除所有锁定名次。修正模型时，相关 `rationale` 和受影响的 `responses` 与错误名次一起开放，其他通过项继续锁定。连续出错时进一步移除旧排序文字并只提供未占用的候选。System 不替 Student 自动补选模型。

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

### 独立图例与双后端检查

两个后端均用原版 `plot_partial_wave(..., single_legend=True)`，且 `config/config_phiss.yaml` 的 `plot.config.legend` 为 false。质量谱和角分布不再单独开启图例。共享图例位于每个模型自己的 `figure/legend.png`，Teacher 读入图例，Student 分批复读时为每批图像附对应图例。不同模型不得混用。无需改动原版 TF-PWA。

用已有三轮扫描的 78 个有效比较检查双侧 σ，快速算法和原版函数逐项一致。另用模拟的 240 个观测事件、900 个归一化事件、三个候选态分别运行两后端的 `main_combine.sh`，各完成两个基准和三个变体，每项 25 组初值。三项 σ 约为 5.2040、13.0734、12.2510，两个后端在输出精度下一致。这组模拟只验证实现和输出格式。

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

`--auto-resume` 优先保留已完成的审阅并从流水重建索引。末批尚未完成时只补缺失的拟合，并根据同一审计文件内的任务标识复用已通过的独立请求，续修未完成字段。任务标识包含步骤、提示词、上下文、图像、模型和接口地址。已计划的扫描直接复用保存的表首，按模型 ID 重新校验优先表、当时的参考拟合 ID、余表和名次变化，不再次出队。显式 `--resume N` 保留前 N 批，重新审阅 N−1，要求该批拟合完整。0 表示重新开始。文件锁避免并发写入。不要在续跑中改变物理输入、候选顺序或诊断阈值。

若要修改判据或轮数，请重新开始。恢复时核对候选顺序、批号连续性、模型 YAML、阈值、轮数、验证开关、扫描去重、提案次数以及原版和快速版的配对来源。已经产生完整拟合结果的任务会复用原产品。对需要回退的部分，系统在 `backup_resume_{rd}/attempt_{id}/` 保留原流水、索引、审计目录及回退位置之后的配置和结果。直接重新启动已有任务也会先备份。旧版流水不支持续接。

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
| `--single_judge_max_rd` | 30 | 单态补充选态上限，可设为 0 |
| `--combine_judge_max_rd` | 10 | 综合阶段补充选态批数上限，可设为 0 |
| `--verify-scan` | 关闭 | 开启后，快速扫描通过还须在同一模型上通过原版扫描 |
| `--uncvg_thr` | 0.2 | 未收敛比例大于等于此值即判难以收敛。非正时由 Teacher 判断 |
| `--sigma_drop_thr` | 3.0 | 删态要求 σ 严格大于此值 |
| `--sigma_add_thr` | 5.0 | 增态要求 σ 小于等于此值 |
| `--unctn_drop_thr` | 0.2 | 删态不确定比例必须严格小于此值 |
| `--unctn_add_thr` | 0.2 | 增态不确定比例必须严格小于此值 |
| `--max_attempts` | 10 | 单次 API 步骤的最大尝试次数 |
| `--api-url` | `https://zgc.apihy.com/v1` | 可用 `PWA_API_URL` 覆盖，使用 Chat Completions |
| `--api-model` | `gpt-6-astra` | 可用 `PWA_API_MODEL` 覆盖，须支持图片 |
| `--api-key` | `PWA_API_KEY` | 未设置环境时为 `replace-with-the-api-keys-provided-by-your-supplier` |
| `--timeout` | 180 | 每次请求超时秒数 |
| `--print-iter` | 100 | BFGS 进度间隔，0 关闭进度输出 |
| `--gpus` | 继承设备可见性 | 如 `0,1`，快速批次按模型分发至独立进程 |
| `--python-bin`、`--tf-pwa-root` | 当前解释器、`../../tf-pwa` | 对应 `PYTHON_BIN`、`TF_PWA_ROOT` |
| `--data-dir` | `../dat` | System 生成初选图表时读取的本地目录。拟合路径仍取 YAML |

机器上仅有一张卡时可省略 `--gpus`。多卡并行的单位是模型或扫描组合，每个进程独立绑定一张卡，在进程内复用积分矩阵。单个模型的 25 个初值依次优化。原版复核沿用原驱动。多卡分发代码已提供，本次只有单卡可实测。

### 结果解读


查看最后一批的 `teacher.signal` 和 `teacher.choice`，按 source 回到对应的快速扫描，检查 `teacher.scan_status[source]` 的两侧计数及可选的 original。严格通过和达到上限后的综合选优都会写最佳 YAML。请连同最终标记和未解决项一起引用。单态阶段的 `fallback` 只表示该模型获准进入扫描，不构成单态通过或最终通过声明。
