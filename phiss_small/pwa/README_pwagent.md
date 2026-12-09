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

- 病态干涉须在同一张质量谱、同一条组分曲线的连续三个有数据的 bin 中核对组分、相干总谱、数据及其误差。当前先筛查每个 bin 的组分均达到总谱与数据较大者两倍，且超出二者至少三倍数据误差的区间。达到两倍但未持续达到三倍时，还须有可归属于该区间的一对强负交叉项支持；每个 bin 均达到三倍且满足误差条件的严重相消可独立判定。轻微超出、孤立涨落及单独的负积分交叉项均可保留。新拟合的 PNG 保存绘图数组实测高度、误差、相消候选区间及质量谱缺口；历史 PNG 按原图估读，影响判定的读数无法分辨时记为待查。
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
    初始化rd=0；
}
Step (2) {
    调用generate_fix，设置analysis_mode="single_init"；
    Step (2.1) {
        如果已存在States_phiss_fix_init.yaml，则
        Step (2.1.1) {
            将States_phiss_fix_init.yaml另存为States_phiss_fix_{rd}.yaml；
        }
        否则
        Step (2.1.2) { [GPT]
            读取源数据（传入源数据所在目录的参数）和States_phiss_all.yaml，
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
        读取States_phiss_trajectory.json和States_phiss_all.yaml，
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
                将States_phiss_fix_{rd-1}.yaml另存为States_phiss_fix_{rd}.yaml；
            }
            Step (4.2.2) {
                以main_combine.sh的方式，传入States_phiss_fix_{rd}.yaml和States_phiss_all.yaml，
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
                以main_combine.sh的方式，传入States_phiss_fix_{rd}.yaml和States_phiss_all.yaml，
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
                将States_phiss_fix_{rd-1}.yaml另存为States_phiss_fix_best.yaml；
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
                    读取States_phiss_trajectory.json和States_phiss_all.yaml，
                    基于States_phiss_fix_{rd-1}.yaml，在满足共轭前提下，输出States_phiss_review_{rd-1}.json（扫描发现不确定候选时，应当为每个不确定候选安排单态复核，如有必要也可以安排多态联合增删）和完整对话记录States_phiss_review_{rd-1}.audit.json，以及写入States_phiss_trajectory.json；
                }
                Step (5.4.1.2) {
                    以类似main_combine.sh的方式，基于States_phiss_fix_{rd-1}.yaml和States_phiss_review_{rd-1}.json，创建jobs_{rd-1}/job_phiss_review/目录，并在该目录下创建各个{mode}_combo_{id}子目录，
                    然后在各个子目录下准备好config_phiss.yaml、Resonances.yaml、States.yaml、fit_witherr_fs.py、run_fit_witherr_fs.sh等配置和代码文件，
                    最后逐个combo提交拟合；
                }
                Step (5.4.1.3) { [GPT]
                    读取jobs_{rd-1}目录下的图片、拟合日志等拟合结果，进行复核（需要注意jobs_{rd-1}/job_phiss_review/目录下的子目录与先前job_phiss_add、job_phiss_drop的对应），
                    输出完整对话记录jobs_{rd-1}.review.json，以及写入States_phiss_trajectory.json；
                }
                Step (5.4.1.4) {
                    若复核后States_phiss_fix_{rd-1}.yaml可通过拟合检查，则
                    将States_phiss_fix_{rd-1}.yaml另存为States_phiss_fix_best.yaml；
                    退出循环；
                }
            }
            Step (5.4.2) { [GPT]
                读取States_phiss_trajectory.json和States_phiss_all.yaml，
                根据最终评估（有复核时采用复核结论）落实扫描确认的必加、必删项；逐项审查有效失败原因和重读观测，核对选出的实际模型能同时检验已定位的局部改动，
                从其列举的全部共振态中，在满足共轭前提下，选取最有可能的若干个共振态，且该共振态组合之前未被作为增删态扫描的基准组合（避免重复全态扫描），
                输出States_phiss_fix_{rd}.yaml和完整对话记录States_phiss_fix_{rd}.audit.json，以及写入States_phiss_trajectory.json；
            }
            Step (5.4.3) {
                以main_combine.sh的方式，传入States_phiss_fix_{rd}.yaml和States_phiss_all.yaml，
                输出jobs_{rd}目录；
            }
            Step (5.4.4) {
                rd+=1；
            }
        }
    }
}
```

失败诊断的 `next_fit.issues` 记录相关态、原始文件、建议动作及理由。复核计划和选态逐文件审查，可依据原图、数值与对照修订初评建议，例如保留原建议删除的 C，改为删除相消伙伴 B。各未决单项须复核。若同时确认一个局部相消区和另一个独立缺强度区，复核计划须包含同时检验两处改动的模型；单项对照可另外保留。选态程序核对 YAML 的真实差异，包括电荷共轭、扫描必加必删项及相消区的净增态数。对缺强度区，按通道、质量和半宽度列出可直接检验的候选。审查后采用反射等其他解释时，应写明机制及可检验的改动。未能定位到具体态不会撤销欠拟合判定。

### 推理过程相关的输出文件说明

1. `pwa312/phiss_small/pwa/config/States_phiss_fix_{rd}.yaml` 是最主要的配置文件，与 `States_phiss_all.yaml` 格式相同。  

2. `pwa312/phiss_small/pwa/config/States_phiss_review_{rd-1}.json` 存储一个指示如何增删的列表，内容格式示例：
```json
[
    {
        "add":
        {
            "kstp": ["K1(1680)p"],
            "kstm": ["K1(1680)m"],
            "kk": []
        },
        "drop": null
    },
    {
        "add": null,
        "drop":
        {
            "kstp": [],
            "kstm": [],
            "kk": ["f2(1810)"]
        }
    },
    {
        "add":
        {
            "kstp": ["K1(1680)p"],
            "kstm": ["K1(1680)m"],
            "kk": []
        },
        "drop":
        {
            "kstp": [],
            "kstm": [],
            "kk": ["f2(1810)"]
        }
    }
]
```
该json不显式写入 `combo_0000`、`add_combo_0003`、`drop_combo_0010`、`combo_0001` 等子目录名，由程序来判断：  
- 对于基准组合，无论该json中是否包含均要进行复核，子目录名为 `combo_0000`；  
- 对于单态增加的复核，子目录名为 `add_{在job_phiss_add目录下对应的原子目录名}`；  
- 对于单态删减的复核，子目录名为 `drop_{在job_phiss_drop目录下对应的原子目录名}`；  
- 对于多态联合增删的复核，子目录名为 `combo_{0001, 0002, ……}`。  

3. `pwa312/phiss_small/pwa/config/States_phiss_trajectory.json` 中持续记录推理轨迹，内容包括每次选择的共振态组合及选择理由、拟合结果及相关分析摘要。  

4. 在推理过程中，`pwa312/phiss_small/pwa/config/audit/` 保存各步的汇总对话。逐拟合读图、同批对照、候选效果和建议文件重读的原始请求与回复保存在其 `parts/` 子目录，共同构成完整审计记录：
```
States_phiss_fix_{rd}.audit.json        # Step (2.1.2)(3.2)(4.3.1)(4.4.1)(5.4.2)
output_{rd-1}.audit.json                # Step (3.1)(4.1)
jobs_{rd-1}.audit.json                  # Step (5.1)
States_phiss_fix_best.audit.json        # Step (5.3.1)
States_phiss_review_{rd-1}.audit.json   # Step (5.4.1.1)
jobs_{rd-1}.review.json                 # Step (5.4.1.3)
```

### 推理过程相关的其他说明

1. GPT API使用文档为 https://docs.apihy.com/ ，平台为 https://zgc.apihy.com ，API Key暂用 `"replace-with-the-api-keys-provided-by-your-supplier"` 占位，使用gpt-6-astra模型。即默认参数可设为：
```
--api-url="https://zgc.apihy.com/v1"
--api-key="replace-with-the-api-keys-provided-by-your-supplier"
--api-model="gpt-6-astra"
```

2. 每个读图请求只处理一个实际拟合目录。读完同批基准和变体后，用数值及已核对的残差观测比较增删前后的变化。每个候选再按本批基准及重复测量判断效果；已明确单态失败的候选按本地规则处理。程序按清单归并基准与全部候选，因此整轮建议无需重抄编号。建议重读的原图或文件按拟合分组，每批最多三份，逐文件记录观测，再供选态与复核引用。分项审计在 `config/audit/parts/` 中保存。仅在提示词、输入证据、模型和接口匹配时复用已接受的分项。回答不符合格式时，该分项重试带回上一次回答及具体错误。可恢复的传输错误重发当前请求，每项最多尝试 11 次；不可重试的 HTTP 错误立即停止，保留诊断。

3. 支持断点续接：  
- --auto-resume自动检测最后一个 `jobs_{rd-1}` 或 `output_{rd-1}` 目录后恢复推理；或--resume {rd}检测到 `jobs_{rd-1}` 或 `output_{rd-1}` 目录后恢复推理。  
- 在检测到 `jobs_{rd-1}` 后，如果有完整的 `jobs_{rd-1}/job_phiss_review/` 子目录则从第(5.4.1.3)步恢复；否则从第(5.1)步恢复。  
- 需要注意的是，在断点续接时，需要备份先前的 `States_phiss_trajectory.json` 到与 `main_pwagent.sh` 同目录的 `backup_resume_{rd}` 目录下，然后清理 `States_phiss_trajectory.json` 退回到断点续接处；并检测是否还有其他后续输出目录、后续配置文件，如有也将它们移动至 `backup_resume_{rd}` 目录下（以免直接覆盖）。

