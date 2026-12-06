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

1. 单态拟合检查即 `analysis_mode=="single_judge"`，判断：拟合结果与数据比较基本符合，不存在过拟合（从一维质量谱来看存在明显的组分冗余）、欠拟合（从一维质量谱来看存在明显的组分缺失）、病态干涉（从一维质量谱来看存在一个较高组分，但这个态在整体上又会被其他态的干涉抵消掉）、难以收敛（传入收敛阈值参数--cvg_thr=0.2。若cvg_thr>0.0，则该项采用数值判断：在多次随机初始值尝试中大于等于cvg_thr比例的次数未能收敛，则认为是难以收敛；例如cvg_thr=0.2时，25次中大于等于5次。若cvg_thr<=0.0，则该项交由GPT主观判断）等情况。  

注：分析拟合结果时，需要关注投影分布（即各个谱图）、Dalitz图、NLL指标、AIC指标、显著性等。  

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
            读取output_{rd-1}目录下的图片、拟合日志等拟合结果，进行分析，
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
                找到"single_judge"阶段的历史记录中的最优共振态组合，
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
                读取States_phiss_trajectory.json和States_phiss_all.yaml，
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
            读取jobs_{rd-1}目录下的图片、拟合日志等拟合结果，进行分析，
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
                找到"combine_judge"阶段的历史记录中的最优共振态组合（包括增删态扫描结果），
                输出为States_phiss_fix_best.yaml和完整对话记录States_phiss_fix_best.audit.json，以及写入States_phiss_trajectory.json；
            }
            Step (5.3.2) {
                退出循环；
            }
        }
        Step (5.4) {
            若均不符合(5.2)与(5.3)的情况，则
            Step (5.4.1) {
                如果在(5.1)中对增删某些共振态能否带来显著改善/显著恶化不确定，则：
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
            "kk": [],
        },
        "drop": null,
    },
    {
        "add": null,
        "drop":
        {
            "kstp": [],
            "kstm": [],
            "kk": ["f2(1810)"],
        },
    },
    {
        "add":
        {
            "kstp": ["K1(1680)p"],
            "kstm": ["K1(1680)m"],
            "kk": [],
        },
        "drop":
        {
            "kstp": [],
            "kstm": [],
            "kk": ["f2(1810)"],
        },
    }
]
```
该json不显式写入 `combo_0000`、`add_combo_0003`、`drop_combo_0010`、`combo_0001` 等子目录名，由程序来判断：  
- 对于基准组合，无论该json中是否包含均要进行复核，子目录名为 `combo_0000`；  
- 对于单态增加的复核，子目录名为 `add_{在job_phiss_add目录下对应的原子目录名}`；  
- 对于单态删减的复核，子目录名为 `drop_{在job_phiss_drop目录下对应的原子目录名}`；  
- 对于多态联合增删的复核，子目录名为 `combo_{0001, 0002, ……}`。  

3. `pwa312/phiss_small/pwa/config/States_phiss_trajectory.json` 中持续记录推理轨迹，内容包括每次选择的共振态组合及选择理由、拟合结果及相关分析摘要。  

4. 在推理过程中，`pwa312/phiss_small/pwa/config/audit/` 目录持续存储完整对话记录：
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

2. 标注了[GPT]的步骤均需调用GPT API，但仍需结合提示词进一步明确哪些需要GPT回答，哪些在本地代码即可解析处理。每次调用GPT均独立，不要继承前一轮对话。GPT输出内容需要经过校验以确保其能支持后续解析处理。如果GPT请求无效超过10次，不输出yaml文件并抛出错误，中断后续推理。  

3. 支持断点续接：  
- --auto-resume自动检测最后一个 `jobs_{rd-1}` 或 `output_{rd-1}` 目录后恢复推理；或--resume {rd}检测到 `jobs_{rd-1}` 或 `output_{rd-1}` 目录后恢复推理。  
- 在检测到 `jobs_{rd-1}` 后，如果有完整的 `jobs_{rd-1}/job_phiss_review/` 子目录则从第(5.4.1.3)步恢复；否则从第(5.1)步恢复。  
- 需要注意的是，在断点续接时，需要备份先前的 `States_phiss_trajectory.json` 到与 `main_pwagent.sh` 同目录的 `backup_resume_{rd}` 目录下，然后清理 `States_phiss_trajectory.json` 退回到断点续接处；并检测是否还有其他后续输出目录、后续配置文件，如有也将它们移动至 `backup_resume_{rd}` 目录下（以免直接覆盖）。

