# PWAgent: LLM-Guided Resonance Selection for Efficient Partial Wave Analysis

## 项目背景

pwa312项目在一台单卡RTX 4090 GPU上部署好了 `python-3.12, cuda-12.5, tensorflow-2.20.0` 的环境，并且已经在tf-pwa目录下执行了 `pip install -v -e .` 命令。  

相关数据集和代码均位于 `/home/inituser/Workspace/pwa312/` 目录下，对应本地的 `pwa312` 文件夹：  
├── `pwa312/tf-pwa` 子目录：来源于 https://github.com/jiangyi15/tf-pwa 是一套现成的拟合算法。  
├── `pwa312/phiss_small/dat` 子目录：待分析的源数据，衰变过程为J/ψ → φK+K-。  
└── `pwa312/phiss_small/pwa` 子目录：分析代码。  
· · · · · · ├── `pwa312/phiss_small/pwa/config` 子目录：存放基本配置文件。  
· · · · · · └── `pwa312/phiss_small/pwa/tool` 子目录：存放单轮拟合的相关代码文件。  

## 关于pwagent的说明

`pwa312/phiss_small/pwa/main_pwagent.sh` 调用 `pwa312/phiss_small/pwa/pwagent/inference.py` 进行推理。  

### 提示词

通过拟合检查的条件单独编写为一个 `termination_prompt.py`，其他skill和prompt在 `generate_fix_prompt.py` 中编写，均使用全英文，并注释上对应的中文翻译。当前的通过拟合检查的条件包括：  

1. 单态拟合检查要求拟合与数据整体符合，同时检查局部过拟合、欠拟合、病态干涉和难以收敛。单次拟合、扫描基准和扫描变体采用同一套投影判据。`--cvg_thr` 默认为 0.2。取正值时，随机起点未收敛的比例达到该值即判为难以收敛（例如 25 次中至少 5 次）；记录缺失时按失败数的可能范围判断。取非正值时结合各起点、极小值与协方差定性判断。

步骤 (3.2) 只在构造起始模型时偏好少选态。从步骤 (4.1) 至步骤 (5) 结束均以拟合证据为准。单态判断同时检查以下证据。

- 病态干涉须在同一张质量谱、同一条组分曲线的连续三个有数据的 bin 中核对组分、相干总谱、数据及其误差。当前先筛查每个 bin 的组分均达到总谱与数据较大者两倍，且超出二者至少三倍数据误差的区间。达到两倍但未持续达到三倍时，还须有可归属于该区间的一对强负交叉项支持；每个 bin 均达到三倍且满足误差条件的严重相消可独立判定。轻微超出、孤立涨落及单独的负积分交叉项均可保留。新拟合按原图哈希单独保存绘图数组的实测高度、误差、相消候选区间及质量谱缺口。缺少匹配读数时按原图估读，影响判定的读数无法分辨时记为待查。
- 欠拟合同时考虑质量谱缺口、角分布和 Dalitz pull 图。分别读出 χ²、Nbins，记录残差的正负、覆盖范围和可能缺强度的质量区；有增删或替换时比较修改前后。χ²/Nbins 是每箱平均 pull 平方，不是扣除拟合参数后的约化 χ²。本过程专家参考基准图为 29.30/16；用于比较，不能据此锁定态表。当前保守筛查将结构化残差且比值至少为 2、或连续三个 bin 数据均比总谱高至少两倍数据误差，列为欠拟合。比值达到 4 而结构尚不明，或必要的 Dalitz 证据不可读，不能放行。低于筛查值时，清楚的谱形和对照证据仍可支持欠拟合。
- 过拟合须定位冗余组分并核对同一数据上的单项删除。检查删前删后的质量谱、角分布、Dalitz 残差与收敛；确认为冗余还要求删态后的 AIC 没有变差。若两个模型另有同一区域的欠拟合，须说明该缺口仍在且删态未引入新的退化。仅凭小分数、态多、极点接近或轻微干涉不足以要求删态。有具体局部和数值不稳定迹象、尚缺对照时，可以提出删态试验。扫描中“删除后不显著恶化”的结论仍按下述三级标准判断。

2. 扫描拟合检查即 `analysis_mode=="combine_judge"`，除了扫描的基准态须通过单态拟合检查以外，还需判断：增加任何一项共振态，拟合结果都不会有显著改善；删除任何一项共振态，拟合结果都会有显著恶化。  

注：改善的判定边界不应根据写死的AIC增益判断，这不利于工作流向其他衰变过程分析拓展。在当前的J/ψ → φK+K-分析中，由于NLL基本收敛到-700左右，自由参数基本在50左右，因此大于10的AIC增益可被认为是显著改善而小于2的可被忽略；但该阈值很可能不适用于其他衰变过程。
请适当结合整体进行主观判断，例如单态增加的AIC增益大多位于哪个区间，明显超出这个区间的共振态就值得考虑；除了数值改善的证据较强以外，也必须通过单态拟合检查，最好还有质量谱、角分布及Dalitz图的支持，才能判定为显著改善；如果存在显著改善，就不能通过当前轮次的扫描检查，并应当在下一轮次增加对应的态。
恶化的判定边界基本与改善的判定边界同理：如果删除某项共振态不显著恶化，同样不能通过当前轮次的扫描检查，并应当在下一轮次删除对应的态；当然，如果某项共振态被删除以后就无法通过单态拟合检查的情形，肯定属于显著恶化。
增加/删除共振态的判断应当同样地分为三级：显著（改善/恶化）、不显著（改善/恶化）、不确定。例如增态时出现轻微改善、持平甚至恶化都应当归为“不显著改善”；删态时出现轻微恶化、持平甚至改善都应当归为“不显著恶化”。另外，除非多项证据倾向性不一（例如增加某个共振态导致NLL降低（好），AIC降低（好），自由参数变多（坏）、角分布及Dalitz图轻微恶化（坏））确实难以定论的情形，尽量对每个共振态的增删给出确定性意见。  

### 推理过程

`pwa312/phiss_small/pwa/pwagent/inference.py` 的推理逻辑为：
```
Step (1) {
    初始化rd=0，从States_phiss_all.yaml生成States_phiss_all.json；断点恢复时校验编号并恢复对应的轮次记录；
    后续[GPT]步骤由GPT判断并给出理由。选态时GPT仅提议有符号整数增删，本地先写入JSON中的增删和完整模型，再转写YAML；
}
Step (2) {
    调用generate_fix，设置analysis_mode="single_init"；
    Step (2.1) {
        如果已存在States_phiss_fix_init.yaml，则
        Step (2.1.1) {
            按目录核对States_phiss_fix_init.yaml，从空模型记录实际增删并生成States_phiss_fix_{rd}.yaml；
        }
        否则
        Step (2.1.2) { [GPT]
            读取源数据（传入源数据所在目录的参数）和States_phiss_all.json，
            从其列举的全部共振态中（例如当前为11对φK*和15种K+K-共振态），在满足共轭前提下，选取较有可能的若干个共振态，每个衰变道选取数量约为一半（例如选取5~6对φK*和7~8种K+K-共振态），
            输出States_phiss_fix_{rd}.yaml和完整对话记录States_phiss_fix_{rd}.audit.json，以及写入States_phiss_trajectory.json；
        }
    }
    Step (2.2) {
        以main_single.sh的方式，传入States_phiss_fix_{rd}.yaml，
        输出output_{rd}目录；
    }
    Step (2.3) {
        rd+=1；
    }
}
Step (3) {
    调用generate_fix，设置analysis_mode="single_refine"，
    Step (3.1) { [GPT]
        读取output_{rd-1}目录下的图片、拟合日志等拟合结果，进行分析，
        输出完整对话记录output_{rd-1}.audit.json，以及写入States_phiss_trajectory.json；
    }
    Step (3.2) { [GPT]
        读取States_phiss_trajectory.json和States_phiss_all.json，
        从其列举的全部共振态中，在满足共轭前提下，选取最有可能的若干个共振态（原则上一开始要选得少，只选最有可能的那些，宁可在一维质量谱上表现出欠拟合后再补缺失的组分，也不要在过拟合后哪个组分都看着还行舍不得删），
        输出States_phiss_fix_{rd}.yaml和完整对话记录States_phiss_fix_{rd}.audit.json，以及写入States_phiss_trajectory.json；
    }
    Step (3.3) {
        以main_single.sh的方式，传入States_phiss_fix_{rd}.yaml，
        输出output_{rd}目录；
    }
    Step (3.4) {
        rd+=1；
    }
}
Step (4) {
    传入参数--single_judge_max_rd=50。将当前rd（此时应该是2）赋值给single_judge_begin_rd。
    while True: {
        调用generate_fix，设置analysis_mode="single_judge"，
        Step (4.1) { [GPT]
            独立读取本次拟合的原始投影、日志、带符号分数及误差；结合已有模型增删对照，保存生效的四项诊断和逐原因的指导性建议，
            输出完整对话记录output_{rd-1}.audit.json，以及写入States_phiss_trajectory.json；
        }
        Step (4.2) {
            若通过拟合检查，则
            Step (4.2.1) {
                以空增删列表沿用上一轮模型，写入JSON后生成States_phiss_fix_{rd}.yaml；
            }
            Step (4.2.2) {
                使用States_phiss_all.json和States_phiss_fix_{rd}.yaml准备完整的单项增删扫描，
                输出jobs_{rd}目录；
            }
            Step (4.2.3) {
                rd+=1；退出循环；
            }
        }
        Step (4.3) {
            若rd - single_judge_begin_rd == single_judge_max_rd，则
            Step (4.3.1) { [GPT]
                读取States_phiss_trajectory.json，
                在该阶段择优，优先选通过单态检查的已拟合组合；若本阶段全部未通过，可将已经成功拟合的组合作为诊断性扫描基准，保留其原失败判定，
                输出为States_phiss_fix_{rd}.yaml和完整对话记录States_phiss_fix_{rd}.audit.json，以及写入States_phiss_trajectory.json；
            }
            Step (4.3.2) {
                使用States_phiss_all.json和States_phiss_fix_{rd}.yaml准备完整的单项增删扫描，
                输出jobs_{rd}目录；
            }
            Step (4.3.3) {
                rd+=1；退出循环；
            }
        }
        Step (4.4) {
            若均不符合(4.2)与(4.3)的情况，则
            Step (4.4.1) { [GPT]
                读取轨迹和全态目录，逐项重读建议文件并记录依据。可以更改建议的目标态，须解释改判原因并落实到实际模型差异。步骤 (3.2) 的稀疏起点偏好到此不再适用。若同时存在病态干涉与欠拟合，在相消的通道和质量区删减或替换伙伴，避免继续叠加；在独立缺强度的质量区可以同时加态或替换，
                从其列举的全部共振态中，在满足共轭前提下，选取最有可能的若干个共振态，且该共振态组合仍未被拟合过（避免重复单态拟合），
                输出States_phiss_fix_{rd}.yaml和完整对话记录States_phiss_fix_{rd}.audit.json，以及写入States_phiss_trajectory.json；
            }
            Step (4.4.2) {
                以main_single.sh的方式，传入States_phiss_fix_{rd}.yaml，
                输出output_{rd}目录；
            }
            Step (4.4.3) {
                rd+=1；
            }
        }
    }
}
Step (5) {
    传入参数--combine_judge_max_rd=5。将当前rd赋值给combine_judge_begin_rd。
    while True: {
        调用generate_fix，设置analysis_mode="combine_judge"，
        Step (5.1) { [GPT]
            分别读取 add、drop（复核时另含 review）每次测量的图片与数值；独立基准均保留。按确切态组合归并重复测量，每个候选与本批基准比较，再汇总全部判定。Step (5) 同样以整体符合、局部冗余及缺失为准，不优先追求态少，
            输出完整对话记录jobs_{rd-1}.audit.json，以及写入States_phiss_trajectory.json；
        }
        Step (5.2) {
            若通过拟合检查，则
            Step (5.2.1) {
                以空增删列表沿用上一轮模型，写入JSON后生成States_phiss_fix_best.yaml；
            }
            Step (5.2.2) {
                退出循环；
            }
        }
        Step (5.3) {
            若rd - combine_judge_begin_rd == combine_judge_max_rd，则
            Step (5.3.1) { [GPT]
                读取States_phiss_trajectory.json，
                从该阶段通过单态检查的历史基准和扫描变体中择优。如果没有合格来源，保留诊断并停止，不能因达到轮次上限而把欠拟合模型写为最终结果，
                输出为States_phiss_fix_best.yaml和完整对话记录States_phiss_fix_best.audit.json，以及写入States_phiss_trajectory.json；
            }
            Step (5.3.2) {
                退出循环；
            }
        }
        Step (5.4) {
            若均不符合(5.2)与(5.3)的情况，则
            Step (5.4.1) {
                如果基准未通过单态检查，或扫描中仍有未决单项，则：
                Step (5.4.1.1) { [GPT]
                    读取States_phiss_trajectory.json和States_phiss_all.json，
                    审查前次诊断和重读证据，给出额外的单项或联合增删试验和依据。本地补齐基准和未决单项，以同一基准分别计算各模型，
                    将计划写入States_phiss_all.json上一轮的review，记录jobs_{rd-1}.plan.audit.json并更新轨迹；
                }
                Step (5.4.1.2) {
                    读取复核计划，在jobs_{rd-1}/job_phiss_review/下创建各个复核任务目录，
                    然后在各个子目录下准备好config_phiss.yaml、Resonances.yaml、States.yaml、fit_witherr_fs.py、run_fit_witherr_fs.sh等配置和代码文件，
                    最后逐个combo提交拟合；
                }
                Step (5.4.1.3) { [GPT]
                    读取jobs_{rd-1}目录下的图片、拟合日志等拟合结果，进行复核（需要注意jobs_{rd-1}/job_phiss_review/目录下的子目录与先前job_phiss_add、job_phiss_drop的对应），
                    输出完整对话记录jobs_{rd-1}.review.json，以及写入States_phiss_trajectory.json；
                }
                Step (5.4.1.4) {
                    若复核后States_phiss_fix_{rd-1}.yaml可通过拟合检查，则
                    以空增删列表沿用上一轮模型，写入JSON后生成States_phiss_fix_best.yaml；
                    退出循环；
                }
            }
            Step (5.4.2) { [GPT]
                读取States_phiss_trajectory.json和States_phiss_all.json，
                根据最终评估（有复核时采用复核结论）落实扫描确认的必加、必删项；逐项审查有效失败原因和重读观测，核对选出的实际模型能同时检验已定位的局部改动，
                从其列举的全部共振态中，在满足共轭前提下，选取最有可能的若干个共振态，且该共振态组合之前未被作为增删态扫描的基准组合（避免重复全态扫描），
                输出States_phiss_fix_{rd}.yaml和完整对话记录States_phiss_fix_{rd}.audit.json，以及写入States_phiss_trajectory.json；
            }
            Step (5.4.3) {
                使用States_phiss_all.json和States_phiss_fix_{rd}.yaml准备完整的单项增删扫描，
                输出jobs_{rd}目录；
            }
            Step (5.4.4) {
                rd+=1；
            }
        }
    }
}
```

失败诊断的 `next_fit.issues` 记录相关态、原始文件、建议动作及理由。复核计划和选态逐文件审查，可依据原图、数值与对照修订初评建议，例如保留原建议删除的 C，改为删除相消伙伴 B。各未决单项须复核。若同时确认一个局部相消区和另一个独立缺强度区，复核计划须包含同时检验两处改动的模型；单项对照可另外保留。本地按编号计算真实模型差异，自动展开电荷共轭对。GPT 须结合扫描结论和相消区的净增态数逐项解释选择。本地发现未处理相消伙伴、在相消区净增态或未对独立缺口尝试邻近组分时会给出警告。对缺强度区，按通道、质量和半宽度列出可直接检验的候选。审查后采用反射等其他解释时，应写明机制及可检验的改动。未能定位到具体态不会撤销欠拟合判定。

### 推理过程相关的输出文件说明

#### 候选态、模型和复核计划

推理启动时，本地从 `config/States_phiss_all.yaml` 构建 `config/States_phiss_all.json`。先按 `kstp` 的顺序逐一核对 `kstm` 的电荷共轭伙伴，每对合成一个以 `p/m` 结尾的字符串，再按原顺序追加 `kk`。后续选态、建议、扫描和复核统一使用 JSON 中的目录。编号为 `candidates` 的数组下标加一。当前 1 到 11 是带电对，12 到 26 是中性态。轮号从 0 开始。

下例节选第 4、5 轮。假设第 4 轮沿用第 3 轮模型进行扫描，随后安排复核，再根据复核结果决定第 5 轮的增删。

```json
{
  "candidates": [
    "K1(1400)p/m", "K1(1650)p/m", "K1(1680)p/m", "K(1830)p/m",
    "K2(1580)p/m", "K2(1770)p/m", "K2(1820)p/m", "K2(2250)p/m",
    "K2(1980)p/m", "K3(2320)p/m", "K3(1780)p/m",
    "f0(980)", "f2(1270)", "f0(1370)", "f2(1430)", "f0(1500)",
    "f2(1525)", "f2(1565)", "f2(1640)", "f0(1710)", "f0(1770)",
    "f2(1810)", "f2(1910)", "f2(1950)", "f0(2100)", "f2(2150)"
  ],
  "rounds": {
    "4": {
      "edits": [],
      "model": [2, 3, 4, 12, 17, 21],
      "review": [
        {"edits": [], "model": [2, 3, 4, 12, 17, 21]},
        {"edits": [-3], "model": [2, 4, 12, 17, 21]},
        {"edits": [1, -3], "model": [1, 2, 4, 12, 17, 21]}
      ]
    },
    "5": {
      "edits": [1, -3, 25],
      "model": [1, 2, 4, 12, 17, 21, 25]
    }
  }
}
```

- `rounds[str(rd)]` 直接定位本轮。GPT 在选态时返回 `edits` 和逐项说明的 `rationale`，正整数表示增加，负整数表示删除。第 0 轮从空模型开始，后续各轮从上一轮的完整模型开始。示例中第 5 轮增加 K1(1400) 的共轭对和 f0(2100)，删除 K1(1680) 的共轭对。
- 本地过滤异常项，在同一次原子写入中依次记录生效的 `edits` 和按编号排序的完整正整数列表 `model`，随后展开为 `config/States_phiss_fix_{rd}.yaml`。提供初始 YAML、通过后沿用模型或从历史中择优时，程序也计算真实差异。最终选择写入顶层 `best`，包含决策轮号 `round`、`edits` 和 `model`，对应 `States_phiss_fix_best.yaml`。
- 第 rd 轮对上一轮扫描的复核计划存入 `rounds[str(rd-1)].review`。数组中每项都相对于该轮基准独立计算，第一项固定复测基准。原单项按完整模型匹配至 `add_combo_XXXX` 或 `drop_combo_XXXX`，保留原扫描目录编号。基准用 `combo_0000`，联合试验依次用 `combo_0001` 等。目录编号和候选态编号各有用途。原独立复核计划文件已取消。
- 第 5 轮的 YAML 展开结果如下。对同一个编号的改动会同时作用于两个电荷分组。

```yaml
kstp: [K1(1400)p, K1(1650)p, K(1830)p]
kstm: [K1(1400)m, K1(1650)m, K(1830)m]
kk: [f0(980), f2(1525), f0(1770), f0(2100)]
```

#### 推理轨迹与对话记录

- `config/States_phiss_trajectory.json` 保存阶段、实际增删、完整模型、选态理由、拟合摘要、失败诊断、重点文件与共振态、重读观测和改判依据。可按 `rounds[rd].selection` 查看决定，按 `analysis`、`review_plan` 和 `review` 追溯来源。
- `config/audit/States_phiss_fix_{rd}.audit.json`（最终为 `States_phiss_fix_best.audit.json`）保存选态请求、各次原始回答、校验结果和生效决定。`related_dialogues` 汇集本轮读图、对照、候选评估、诊断、重读和复核等对话。原始回复保留未过滤的条目，`effective_answer` 给出实际执行结果及警告。自动采用初始配置或沿用通过的模型时，记录来源和理由。
- 分项审计保存在 `config/audit/parts/`。单态汇总为 `output_{rd-1}.audit.json`，扫描初评、复核计划和复评分别为 `jobs_{rd-1}.audit.json`、`jobs_{rd-1}.plan.audit.json`、`jobs_{rd-1}.review.json`，均位于 `config/audit/`。
- 分析只读已有拟合产物。发送图片时直接读取原图，审计中保留路径、内容摘要和文字观测。重点质量区、异常组分和建议复查的文件以文字标出。新拟合绘图时另存原始数值读数到 `config/audit/measurements/`，用原图 SHA-256 匹配。分析不改写原图、日志、参数、分数表或误差矩阵，也不生成标注图或拼图副本。

### GPT 输出要求与本地校验

提示词始终要求完整的物理判断、精确路径、有效的整数编号和每项改动的证据。校验器独立判断下游能否安全使用回答。可恢复的问题输出 Warning，继续处理有效内容。表中的“重试”针对当前请求，拟合证据不足导致的“待查”属于物理判定，不能据此通过拟合检查。

| 环节 | 必须满足的条件 | 警告及恢复方式 |
| --- | --- | --- |
| 全部 GPT 调用 | 正常结束、能无歧义解析的单份 JSON。截断、拒答、重复键、多个答案、非法非有限数值要求重试。 | 允许 JSON 代码围栏和完整对象后多余的一个右花括号。选态时可识别单独的整数数组，缺理由仍警告。 |
| Step (1) 目录与恢复 | 本地检查带电配对、唯一性、编号顺序和已记录模型。恢复时如目录顺序变化或历史模型与 YAML 不符，停止以免套用错误编号。 | 可从已核对的轨迹重建缺失的编号记录。 |
| Step (2.1.2)、(3.2)、(4.4.1)、(5.4.2) 选态 | 需要可解析的增删数组，应用后模型须非空。缺数组或删至空模型时重试。 | 小数、字符串、布尔值、零、越界编号等逐项跳过。同号重复只处理一次。同一编号正负并存则整项跳过。已存在的增加、缺失的删除均跳过。只要余下模型可用，即使没有生效改动、缺少理由、起始比例偏离、重复拟合或漏做扫描建议，也警告后转写。 |
| Step (3.1)、(4.1)、(5.1)、(5.4.1.3) 投影与对照 | 核对整体符合布尔值、必要诊断状态、质量谱读数来源、Dalitz 残差类型与可用数值。缺关键判断、完全漏读必需投影或关键字段无法解释时重试。 | 忽略额外路径、不可靠的波名及无效区间。无法核实的质量谱窗口按待查处理；文字依据缺失给出警告。物理判据由本地逐项计算，独立于格式校验。 |
| Step (5.1)、(5.4.1.3) 扫描 | 本地核对两批基准、每个单项和复核基准，按模型匹配重复测量。GPT 的效果须为显著、不显著或不确定；非法分类重试。 | 缺证据文字时警告。单态结论冲突或数值不足以支持显著改善时保留不确定，进入复核判断。 |
| 失败建议、重读及逐原因审查 | 重读仅允许本轮拟合目录中实际存在的文件。分析结论和实际改动以本地记录为准。 | 错误、越界、失效的路径警告后跳过，保留其他有效文件。缺建议、重读说明、选态依据或改判理由均警告，保留原始诊断。 |
| Step (5.4.1.1) 复核计划 | GPT 给出 `tests`，每项是一组有符号整数。本地自动补入基准和所有未决单项。若必须删去仅剩的态，须给出含替代态的联合试验。 | 额外试验按同样规则过滤，无效、重复或空模型跳过。缺少必要的最后一态替换试验时重试。 |
| Step (4.3.1)、(5.3.1) 历史择优 | `source` 必须精确匹配该阶段可选的已拟合来源，否则重试。最终阶段无合格来源时停止。 | GPT 给出的差异与来源冲突时警告，采用该来源的真实模型和差异。 |

### 推理过程相关的代码功能说明

入口脚本 `main_pwagent.sh` 选择 Python 解释器并向 `pwagent/inference.py` 转发参数。`pwagent/` 下各文件的分工如下。

| 文件 | 功能 |
| --- | --- |
| `inference.py` | 驱动各阶段，检查断点，备份并恢复轮次和复核状态。 |
| `trajectory.py` | 维护工作流锁、轨迹、已拟合模型、扫描完整性和择优资格。 |
| `state_catalog.py` | 构建候选目录，转换编号和电荷对，过滤增删，写入各轮模型及复核索引。 |
| `generate_fix.py` | 组织每轮分析、复核、选态、历史择优、审计汇总和 YAML 输出。 |
| `generate_fix_prompt.py` | 定义读图、比较、建议、重读、复核、选态和重试提示词。 |
| `analyze_api.py` | 发送请求，解析回答，重试当前分项，记录对话、警告与生效结果。 |
| `reply_fields.py` | 解析文本、枚举、数值和列表，处理缺少文字说明的情况。 |
| `read_source_data.py` | 读取实测四动量、事件权重，构造初始化所需的质量谱。 |
| `launch_fit.py` | 从 JSON 模型准备单态、增删扫描及复核任务，运行拟合并核验复核产物。 |
| `record_projections.py` | 调用拟合驱动，读取绘图对象中的质量谱和 Dalitz 数值，单独记录原始读数。 |
| `read_fit_product.py` | 读取拟合日志、参数、分数表、协方差及原图，计算匹配的拟合差异。 |
| `assess_projections.py` | 逐次评估投影，匹配对照，按候选合并结论并提取未决项和建议增删。 |
| `termination_prompt.py` | 核对观测证据，执行病态干涉、欠拟合、过拟合和收敛判据，汇总通过条件。 |
| `fit_advice.py` | 定位失败相关质量区与候选态，筛选和重读文件，记录逐项建议及改判依据。 |

### 推理过程相关的其他说明

1. GPT API使用文档为 https://docs.apihy.com/ ，平台为 https://zgc.apihy.com ，API Key暂用 `"replace-with-the-api-keys-provided-by-your-supplier"` 占位，使用gpt-6-astra模型。即默认参数可设为：
```
--api-url="https://zgc.apihy.com/v1"
--api-key="replace-with-the-api-keys-provided-by-your-supplier"
--api-model="gpt-6-astra"
```

2. 每个读图请求只处理一个实际拟合目录。读完同批基准和变体后，用数值及已核对的残差观测比较增删前后的变化。每个候选再按本批基准及重复测量判断效果；已明确单态失败的候选按本地规则处理。程序按清单归并基准与全部候选，因此整轮建议无需重抄编号。建议重读的原图或文件按拟合分组，每批最多三份，逐文件记录观测，再供选态与复核引用。分项审计在 `config/audit/parts/` 中保存。仅在提示词、输入证据、模型和接口匹配时复用已接受的分项。API 优先请求 JSON 对象；接口明确报告不支持该选项时，自动改用提示词约定格式。可以无歧义解释的表示差异由本地处理，包括带约等号的单个估读值、用列表或对象描述的残差区域，以及完整 JSON 对象后多出的一个右花括号。两个答案、截断对象、重复字段和数值范围不会被当作一个确定的读数。影响后续正确性的字段错误会触发定向重试。遇到语法错误或重复字段错误时，从原证据重新作答。可恢复的传输错误重发当前请求，每项最多尝试 11 次。重新作答仍逐字返回相同无效回复时提前停止，保留原始回复和失败原因。

GPT 提供有物理含义的观察、定性判断、候选影响和修改理由。已提供的绘图数值无需抄回；收敛阈值、病态干涉的数值判据、扫描基准匹配、复核组合及最终模型差异均由程序计算或核对。逐文件重读所得证据自动附入复核和选态结果。原始回复和生效结果分别保存，因此格式归一化不会改写原始观测记录。

3. 支持断点续接：  
- --auto-resume自动检测最后一个 `jobs_{rd-1}` 或 `output_{rd-1}` 目录后恢复推理；或--resume {rd}检测到 `jobs_{rd-1}` 或 `output_{rd-1}` 目录后恢复推理。  
- 在检测到 `jobs_{rd-1}` 后，如果 `jobs_{rd-1}/job_phiss_review/` 完整且与 JSON 中的复核计划、扫描来源和配置一致，则从第(5.4.1.3)步恢复；否则从第(5.1)步恢复。  
- 需要注意的是，在断点续接时，需要备份先前的 `States_phiss_trajectory.json` 和 `States_phiss_all.json` 到与 `main_pwagent.sh` 同目录的 `backup_resume_{rd}` 目录下，然后将轨迹及模型索引同步退回到断点续接处；并检测是否还有其他后续输出目录、后续配置文件，如有也将它们移动至 `backup_resume_{rd}` 目录下（以免直接覆盖）。

