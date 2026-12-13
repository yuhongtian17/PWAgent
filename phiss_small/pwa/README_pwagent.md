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

`pwa312/phiss_small/pwa/main_pwagent.sh` 调用 `pwa312/phiss_small/pwa/pwagent/system/inference.py` 进行推理。  
`inference.py` 迭代调用  
- System Agent（相关代码存储在 `pwa312/phiss_small/pwa/pwagent/system/` 中）
- Teacher Agent（相关代码存储在 `pwa312/phiss_small/pwa/pwagent/teacher/` 中）
- Student Agent（相关代码存储在 `pwa312/phiss_small/pwa/pwagent/student/` 中）
进行推理。  

### 推理过程概览

`inference.py` 的推理逻辑为：
```
Step (1) {
    Step (1.1) { [System]
        初始化rd=0。
    }
    Step (1.2) { [System]
        从States_phiss_all.yaml生成States_phiss_select.json。
    }
}
Step (2) {
    Step (2.1) { [System]
        此时的分析阶段analysis_stage="single_init"。
    }
    Step (2.2) { [Student]
        如果已存在States_phiss_fix_init.yaml，则
        Step (2.2.1) {
            输入States_phiss_fix_init.yaml、States_phiss_select.json、States_phiss_trajectory.json；
            写入States_phiss_select.json；
            输出States_phiss_fix_{rd}.yaml；
            写入States_phiss_trajectory.json；
            -----
            注：不使用GPT API，本地处理即可。参照States_phiss_select.json对States_phiss_fix_init.yaml进行校验，符合的共振态均写入States_phiss_select.json，再根据它输出States_phiss_fix_{rd}.yaml。在States_phiss_trajectory.json中记录这次另存为的过程。
        }
        否则
        Step (2.2.2) {
            输入源数据、States_phiss_select.json、States_phiss_trajectory.json；
            写入States_phiss_select.json；
            输出States_phiss_fix_{rd}.yaml；
            输出States_phiss_fix_{rd}.audit.json；
            写入States_phiss_trajectory.json；
            -----
            注：使用GPT API。读取源数据进行一次大致的估计，从全部候选共振态中（例如当前为11对φK*和15种K+K-共振态），在满足共轭前提下，选取较有可能的若干个共振态，每个衰变道选取数量约为一半（例如选取5~6对φK*和7~8种K+K-共振态）。先写入States_phiss_select.json，再根据它输出States_phiss_fix_{rd}.yaml；以及输出调用GPT API推理时的完整对话记录States_phiss_fix_{rd}.audit.json。本步骤的摘要内容写入States_phiss_trajectory.json。
        }
    }
    Step (2.3) { [System]
        输入States_phiss_fix_{rd}.yaml；
        输出output_{rd}目录；
        rd+=1。
        -----
        注：以main_single.sh的方式进行单态拟合。
    }
}
Step (3) {
    Step (3.1) { [System]
        此时的分析阶段analysis_stage="single_refine"。
    }
    Step (3.2) { [Teacher]
        输入output_{rd-1}目录、States_phiss_trajectory.json；
        输出output_{rd-1}.guide.json；
        输出output_{rd-1}.audit.json；
        写入States_phiss_trajectory.json；
        -----
        注：使用GPT API。读取output_{rd-1}目录下的图片、拟合日志等拟合结果，结合先前推理轨迹，进行分析。将拟合结果整体分析、建议重点关注哪些拟合结果、建议增删哪些共振态等内容输出为output_{rd-1}.guide.json，以及输出调用GPT API推理时的完整对话记录output_{rd-1}.audit.json。本步骤的摘要内容写入States_phiss_trajectory.json。在该步中，原则上一开始要选得少，只选最有可能的那些。
    }
    Step (3.3) { [Student]
        输入output_{rd-1}目录、output_{rd-1}.guide.json、States_phiss_select.json、States_phiss_trajectory.json；
        写入States_phiss_select.json；
        输出States_phiss_fix_{rd}.yaml；
        输出States_phiss_fix_{rd}.audit.json；
        写入States_phiss_trajectory.json；
        -----
        注：使用GPT API。读取output_{rd-1}.guide.json，结合output_{rd-1}目录，逐条回应建议重点关注的拟合结果、建议增删的共振态，是否还需要考虑其他共振态，最终确定增删哪些态。先写入States_phiss_select.json，再根据它输出States_phiss_fix_{rd}.yaml；以及输出调用GPT API推理时的完整对话记录States_phiss_fix_{rd}.audit.json。本步骤的摘要内容写入States_phiss_trajectory.json。
    }
    Step (3.4) { [System]
        输入States_phiss_fix_{rd}.yaml；
        输出output_{rd}目录；
        rd+=1。
        -----
        注：以main_single.sh的方式进行单态拟合。
    }
}
Step (4) {
    Step (4.1) { [System]
        此时的分析阶段analysis_stage="single_judge"。
        传入参数--single_judge_max_rd=50。
        将当前rd（此时应该是2）赋值给single_judge_begin_rd。
    }
    while True: {
        Step (4.2) { [Teacher]
            输入output_{rd-1}目录、States_phiss_trajectory.json；
            给出判定信号：通过单态拟合检查/未通过单态拟合检查但到达轮数上限（即rd - single_judge_begin_rd == single_judge_max_rd）/未通过单态拟合检查也未到达轮数上限；
            输出output_{rd-1}.guide.json；
            输出output_{rd-1}.audit.json；
            写入States_phiss_trajectory.json；
            -----
            注：使用GPT API。读取output_{rd-1}目录下的图片、拟合日志等拟合结果，结合先前推理轨迹，进行分析和判定。将拟合结果整体分析和判定、如果判定不通过建议重点关注哪些拟合结果、建议增删哪些共振态等内容输出为output_{rd-1}.guide.json，以及输出调用GPT API推理时的完整对话记录output_{rd-1}.audit.json。本步骤的摘要内容写入States_phiss_trajectory.json。
            -----
            单态拟合检查要求拟合与数据整体符合，同时检查局部过拟合（从一维质量谱来看某些质量段存在明显的组分冗余）、欠拟合（从一维质量谱来看某些质量段存在明显的组分缺失）、严重病态干涉（从一维质量谱来看存在一个较高组分，但这个态在整体上又会被其他态的干涉抵消掉）、难以收敛（传入收敛阈值参数--cvg_thr=0.2。若cvg_thr>0.0，则该项采用数值判断：在多次随机初始值尝试中大于等于cvg_thr比例的次数未能收敛，则认为是难以收敛；例如cvg_thr=0.2时，25次中大于等于5次。若cvg_thr<=0.0，则该项交由GPT主观判断）。
        }
        Step (4.3) {
            若判定信号为“通过单态拟合检查”，则
            Step (4.3.1) { [Student]
                写入States_phiss_select.json；
                输出States_phiss_fix_{rd}.yaml；
                写入States_phiss_trajectory.json；
                -----
                注：不使用GPT API，本地处理即可。在States_phiss_select.json中写入该轮"edit": []，对应的"model"也照抄前一个振幅模型，再照抄输出States_phiss_fix_{rd}.yaml。在States_phiss_trajectory.json中记录这次另存为的过程。
            }
            Step (4.3.2) { [System]
                输入States_phiss_all.yaml和States_phiss_fix_{rd}.yaml；
                输出jobs_{rd}目录；
                rd+=1；
                退出循环。
                -----
                注：以main_combine.sh的方式进行增删态扫描。
            }
        }
        Step (4.4) {
            若判定信号为“未通过单态拟合检查但到达轮数上限”，则
            Step (4.4.1) { [Student]
                输入States_phiss_select.json、States_phiss_trajectory.json；
                写入States_phiss_select.json；
                输出States_phiss_fix_{rd}.yaml；
                输出States_phiss_fix_{rd}.audit.json；
                写入States_phiss_trajectory.json；
                -----
                注：使用GPT API。读取States_phiss_select.json、States_phiss_trajectory.json，在已拟合过的振幅模型中选择一个综合表现最优的组合。先写入States_phiss_select.json，再根据它输出States_phiss_fix_{rd}.yaml；以及输出调用GPT API推理时的完整对话记录States_phiss_fix_{rd}.audit.json。本步骤的摘要内容写入States_phiss_trajectory.json。
            }
            Step (4.4.2) { [System]
                输入States_phiss_all.yaml、States_phiss_fix_{rd}.yaml；
                输出jobs_{rd}目录；
                rd+=1；
                退出循环。
                -----
                注：以main_combine.sh的方式进行增删态扫描。
            }
        }
        Step (4.5) {
            若判定信号为“未通过单态拟合检查也未到达轮数上限”，则
            Step (4.5.1) { [Student]
                输入output_{rd-1}目录、output_{rd-1}.guide.json、States_phiss_select.json、States_phiss_trajectory.json；
                写入States_phiss_select.json；
                输出States_phiss_fix_{rd}.yaml；
                输出States_phiss_fix_{rd}.audit.json；
                写入States_phiss_trajectory.json；
                -----
                注：使用GPT API。读取output_{rd-1}.guide.json，结合output_{rd-1}目录，逐条回应建议重点关注的拟合结果、建议增删的共振态，是否还需要考虑其他共振态，最终确定增删哪些态。先写入States_phiss_select.json，再根据它输出States_phiss_fix_{rd}.yaml；以及输出调用GPT API推理时的完整对话记录States_phiss_fix_{rd}.audit.json。本步骤的摘要内容写入States_phiss_trajectory.json。
            }
            Step (4.5.2) { [System]
                输入States_phiss_fix_{rd}.yaml；
                输出output_{rd}目录；
                rd+=1。
                -----
                注：以main_single.sh的方式进行单态拟合。
            }
        }
    }
}
Step (5) {
    Step (5.1) { [System]
        此时的分析阶段analysis_stage="combine_judge"。
        传入参数--combine_judge_max_rd=5。
        将当前rd赋值给combine_judge_begin_rd。
    }
    while True: {
        Step (5.2) { [Teacher]
            输入jobs_{rd-1}目录、States_phiss_trajectory.json；
            给出判定信号：通过扫描拟合检查/未通过扫描拟合检查但到达轮数上限（即rd - combine_judge_begin_rd == combine_judge_max_rd）/未通过扫描拟合检查也未到达轮数上限；
            输出jobs_{rd-1}.guide.json；
            输出jobs_{rd-1}.audit.json；
            写入States_phiss_trajectory.json；
            -----
            注：使用GPT API。读取jobs_{rd-1}目录下的图片、拟合日志等拟合结果，结合先前推理轨迹，进行分析和判定。将拟合结果整体分析和判定、如果判定不通过建议重点关注哪些拟合结果、建议增删哪些共振态等内容输出为jobs_{rd-1}.guide.json，以及输出调用GPT API推理时的完整对话记录jobs_{rd-1}.audit.json。本步骤的摘要内容写入States_phiss_trajectory.json。
            -----
            扫描拟合检查除了基准振幅模型须通过单态拟合检查以外，还需判断：增加任何一项共振态，拟合结果都不会有显著优化；删除任何一项共振态，拟合结果都会有显著恶化。
            优化的判定边界不应根据写死的AIC增益判断，这不利于工作流向其他衰变过程分析拓展。在当前的J/ψ → φK+K-分析中，由于NLL基本收敛到-700左右，自由参数基本在50左右，因此大于10的AIC增益可被认为是显著优化而小于2的可被忽略；但该阈值很可能不适用于其他衰变过程。
            请适当结合整体进行主观判断，例如单态增加的AIC增益大多位于哪个区间，明显超出这个区间的共振态就值得考虑；除了数值优化的证据较强以外，也必须通过单态拟合检查，最好还有质量谱、角分布及Dalitz图的支持，才能判定为显著优化；如果存在显著优化，就不能通过当前轮次的扫描检查，并应当在下一轮次增加对应的态。
            恶化的判定边界基本与优化的判定边界同理：如果删除某项共振态不显著恶化，同样不能通过当前轮次的扫描检查，并应当在下一轮次删除对应的态；当然，如果某项共振态被删除以后就无法通过单态拟合检查的情形，肯定属于显著恶化。
            增加/删除共振态的判断应当同样地分为三级：显著（优化/恶化）、不显著（优化/恶化）、不确定。例如增态时出现轻微优化、持平甚至恶化都应当归为“不显著优化”；删态时出现轻微恶化、持平甚至优化都应当归为“不显著恶化”。另外，除非多项证据倾向性不一（例如增加某个共振态导致NLL降低（好），AIC降低（好），自由参数变多（坏）、角分布及Dalitz图轻微恶化（坏））确实难以定论的情形，尽量对每个共振态的增删给出确定性意见。
            如果判断为“不确定”的共振态只占少数，其他大多数共振态的判断都支持基准振幅模型通过扫描拟合检查（增态时不显著优化、删态时显著恶化），则允许通过扫描拟合检查（“只占少数”的判断依靠传入阈值参数--states_thr=0.2。若states_thr>0.0，则“只占少数”采用数值判断：在全部共振态的增删中小于states_thr比例的态“不确定”，则认为是“只占少数”；例如states_thr=0.2时，26个态中小于5.2个。若states_thr<=0.0，则“只占少数”交由GPT主观判断）。
        }
        Step (5.3) {
            若判定信号为“通过扫描拟合检查”，则
            Step (5.3.1) { [Student]
                写入States_phiss_select.json；
                输出States_phiss_fix_best.yaml；
                写入States_phiss_trajectory.json；
                -----
                注：不使用GPT API，本地处理即可。在States_phiss_select.json中写入该轮"edit": []，对应的"model"也照抄前一个振幅模型，再照抄输出States_phiss_fix_best.yaml。在States_phiss_trajectory.json中记录这次另存为的过程。
            }
            Step (5.3.2) { [System]
                退出循环。
            }
        }
        Step (5.4) {
            若判定信号为“未通过扫描拟合检查但到达轮数上限”，则
            Step (5.4.1) { [Student]
                输入States_phiss_select.json、States_phiss_trajectory.json；
                写入States_phiss_select.json；
                输出States_phiss_fix_best.yaml；
                输出States_phiss_fix_best.audit.json；
                写入States_phiss_trajectory.json；
                -----
                注：使用GPT API。读取States_phiss_select.json、States_phiss_trajectory.json，在已拟合过的振幅模型（包括增删态后的模型）中选择一个综合表现最优的组合，优先选择能通过单态拟合检查的。先写入States_phiss_select.json，再根据它输出States_phiss_fix_best.yaml；以及输出调用GPT API推理时的完整对话记录States_phiss_fix_best.audit.json。本步骤的摘要内容写入States_phiss_trajectory.json。
            }
            Step (5.4.2) { [System]
                退出循环。
            }
        }
        Step (5.5) {
            若判定信号为“未通过扫描拟合检查也未到达轮数上限”，则
            Step (5.5.1) { [Student]
                输入jobs_{rd-1}目录、jobs_{rd-1}.guide.json、States_phiss_select.json、States_phiss_trajectory.json；
                写入States_phiss_select.json；
                输出States_phiss_fix_{rd}.yaml；
                输出States_phiss_fix_{rd}.audit.json；
                写入States_phiss_trajectory.json；
                -----
                注：使用GPT API。读取jobs_{rd-1}.guide.json，结合jobs_{rd-1}目录，逐条回应建议重点关注的拟合结果、建议增删的共振态，是否还需要考虑其他共振态，最终确定增删哪些态。先写入States_phiss_select.json，再根据它输出States_phiss_fix_{rd}.yaml；以及输出调用GPT API推理时的完整对话记录States_phiss_fix_{rd}.audit.json。本步骤的摘要内容写入States_phiss_trajectory.json。
            }
            Step (5.5.2) { [System]
                输入States_phiss_all.yaml、States_phiss_fix_{rd}.yaml；
                输出jobs_{rd}目录；
                rd+=1；
                -----
                注：以main_combine.sh的方式进行增删态扫描。
            }
        }
    }
}
```

### 共振态选择的记录文件的数据结构

推理开始时，首先根据 `config/States_phiss_all.yaml` 构建 `config/States_phiss_select.json`，例如：  
```
{
    "candidates": [
        "K1(1400)p/m", "K1(1650)p/m", "K1(1680)p/m", "K(1830)p/m", "K2(1580)p/m",
        "K2(1770)p/m", "K2(1820)p/m", "K2(2250)p/m", "K2(1980)p/m", "K3(2320)p/m",
        "K3(1780)p/m",
        "f0(980)", "f2(1270)", "f0(1370)", "f2(1430)",
        "f0(1500)", "f2(1525)", "f2(1565)", "f2(1640)", "f0(1710)",
        "f0(1770)", "f2(1810)", "f2(1910)", "f2(1950)", "f0(2100)",
        "f2(2150)",
    ],
    "rounds": [],
}
```
约定"candidates"列表中的每个共振态分别对应编号1, 2, 3, ..., 24, 25, 26（即索引编号加1）。  
接下来，每轮分析都会记为一个字典，对应写入"rounds"列表。字典含3项内容"rd"（对应的rd值）、"edit"（需要增删的共振态，正整数表示增加，负整数表示删除）、"model"（经过增删后的振幅模型）。例如第一轮后：  
```
{
    "candidates": [
        "K1(1400)p/m", "K1(1650)p/m", "K1(1680)p/m", "K(1830)p/m", "K2(1580)p/m",
        "K2(1770)p/m", "K2(1820)p/m", "K2(2250)p/m", "K2(1980)p/m", "K3(2320)p/m",
        "K3(1780)p/m",
        "f0(980)", "f2(1270)", "f0(1370)", "f2(1430)",
        "f0(1500)", "f2(1525)", "f2(1565)", "f2(1640)", "f0(1710)",
        "f0(1770)", "f2(1810)", "f2(1910)", "f2(1950)", "f0(2100)",
        "f2(2150)",
    ],
    "rounds": [
        {
            "rd": 0,
            "edit": [1, 2, 8, 9, 10, 12, 13, 16, 17, 19, 20, 22, 25, 26],
            "model": [1, 2, 8, 9, 10, 12, 13, 16, 17, 19, 20, 22, 25, 26],
        },
    ],
}
```
对应的 `config/States_phiss_fix_0.yaml` 即为：  
```
kstp:
    - K1(1400)p
    - K1(1650)p
    - K2(2250)p
    - K2(1980)p
    - K3(2320)p
kstm:
    - K1(1400)m
    - K1(1650)m
    - K2(2250)m
    - K2(1980)m
    - K3(2320)m
kk:
    - f0(980)
    - f2(1270)
    - f0(1500)
    - f2(1525)
    - f2(1640)
    - f0(1710)
    - f2(1810)
    - f0(2100)
    - f2(2150)
```
第二轮后：  
```
{
    "candidates": [
        "K1(1400)p/m", "K1(1650)p/m", "K1(1680)p/m", "K(1830)p/m", "K2(1580)p/m",
        "K2(1770)p/m", "K2(1820)p/m", "K2(2250)p/m", "K2(1980)p/m", "K3(2320)p/m",
        "K3(1780)p/m",
        "f0(980)", "f2(1270)", "f0(1370)", "f2(1430)",
        "f0(1500)", "f2(1525)", "f2(1565)", "f2(1640)", "f0(1710)",
        "f0(1770)", "f2(1810)", "f2(1910)", "f2(1950)", "f0(2100)",
        "f2(2150)",
    ],
    "rounds": [
        {
            "rd": 0,
            "edit": [1, 2, 8, 9, 10, 12, 13, 16, 17, 19, 20, 22, 25, 26],
            "model": [1, 2, 8, 9, 10, 12, 13, 16, 17, 19, 20, 22, 25, 26],
        },
        {
            "rd": 1,
            "edit": [-9, -10, -13, -16, -20, -25, -26],
            "model": [1, 2, 8, 12, 17, 19, 22],
        },
    ],
}
```
对应的 `config/States_phiss_fix_1.yaml` 即为：  
```
kstp:
    - K1(1400)p
    - K1(1650)p
    - K2(2250)p
kstm:
    - K1(1400)m
    - K1(1650)m
    - K2(2250)m
kk:
    - f0(980)
    - f2(1525)
    - f2(1640)
    - f2(1810)
```
在具体处理时：  
- 每轮分析从GPT API的输出中解析"edit"，再根据"edit"本地处理为"model"。
- 如果需要增加的共振态在先前振幅模型中已存在，或需要删除的态在先前振幅模型中不存在，则跳过该共振态，并抛出一个Warning信息。
- 如果同一个共振态在增删列表里被矛盾提到（例如同时存在-3和3），则跳过该共振态，并抛出一个Warning信息。
- 如果出现异常项（例如输出了一个小数或者非数字字符串），则跳过该项，并抛出一个Warning信息。

### 推理过程中的其他输出文件

`config/audit/*.guide.json` 保存Teacher Agent对Student Agent选态的指导意见。  
`config/audit/*.audit.json` 保存调用GPT API推理时的完整对话记录。  
`config/States_phiss_trajectory.json` 保存推理轨迹的摘要内容。  
`output_{rd}` 目录和 `jobs_{rd}` 目录的说明请参考 `README_tool.md`。  

### System Agent

`pwa312/phiss_small/pwa/pwagent/system/` 目录包含以下文件：  
- `inference.py`：统筹规划各阶段推理；
- `launch_fit.py`：从JSON文件准备单态拟合、增删态扫描任务，运行拟合；
- `json_writer.py`：执行 `*.guide.json`、`*.audit.json`、`States_phiss_select.json`、`States_phiss_trajectory.json` 等文件的写入。Teacher Agent和Student Agent均调用此处代码；
- `resume.py`：断点续接的检测与文件准备工作；
- `utils.py`：其他杂项代码等；

### Teacher Agent

`pwa312/phiss_small/pwa/pwagent/teacher/` 目录包含以下文件：  
- `teacher_main.py`：使用GPT API。读取 `output_{rd-1}` 或 `jobs_{rd-1}` 目录下的图片、拟合日志等拟合结果，结合先前推理轨迹，进行分析和判定；如果判定不通过建议重点关注哪些拟合结果、建议增删哪些共振态；
- `teacher_prompt.py`：适配 `teacher_main.py` 的提示词；
- `teacher_api_validator.py`：对GPT API回答内容的校验器；
- `teacher_utils.py`：`teacher_main.py` 所需要的杂项代码等；

判读拟合结果不要使用写死的数值阈值，不要修改或以副本形式修改已有拟合结果，读取、分析、计算出的数据等内容也以文本形式记录到适当的json文件中（`*.guide.json`、`*.audit.json`、`States_phiss_trajectory.json`）。  
建议应当逐条编写，便于Student Agent后续逐条回应。  
提示词使用全英文，并注释上对应的全文中文翻译。  

### Student Agent

`pwa312/phiss_small/pwa/pwagent/student/` 目录包含以下文件：
- `student_main.py`：使用GPT API。读取源数据，或读取 `*.guide.json`，结合 `output_{rd-1}` 或 `jobs_{rd-1}` 目录，逐条回应建议重点关注的拟合结果、建议增删的共振态，是否还需要考虑其他共振态，最终确定增删哪些态；
- `student_prompt.py`：适配 `student_main.py` 的提示词；
- `student_api_validator.py`：对GPT API回答内容的校验器；
- `student_utils.py`：`student_main.py` 所需要的杂项代码等；

提示词使用全英文，并注释上对应的全文中文翻译。  

### 校验器

提示词始终给出完整的、严格的要求，再由校验器独立判断下游能否安全使用回答。可恢复的问题输出Warning，继续处理有效内容（例如Teacher Agent建议重点关注的拟合结果文件不存在，后续Student Agent可以跳过该文件，在逐条回应中予以声明；又例如Student Agent对某一建议增删的共振态未予回应，但最终输出的"edit"列表是合法的。这些情况均只需Warning即可）；严重影响后续推理正确性的输出Error，要求GPT重新回答。GPT无效回答--max_attempts=10次后抛出错误，中断推理。

### 推理过程相关的其他说明

1. GPT API使用文档为 https://docs.apihy.com/ ，平台为 https://zgc.apihy.com ，API Key暂用 `"replace-with-the-api-keys-provided-by-your-supplier"` 占位，使用gpt-6-astra模型。即默认参数可设为：
```
--api-url="https://zgc.apihy.com/v1"
--api-key="replace-with-the-api-keys-provided-by-your-supplier"
--api-model="gpt-6-astra"
--timeout=180
```

2. 支持断点续接：  
- --auto-resume自动检测最后一个 `jobs_{rd-1}` 或 `output_{rd-1}` 目录后恢复推理；或--resume {rd}检测到 `jobs_{rd-1}` 或 `output_{rd-1}` 目录后恢复推理。
- 检测到目录后均从Teacher Agent开始重新推理，即从第(3.2)/(4.2)/(5.2)步恢复。
- 在断点续接时，需要备份先前的 `config/States_phiss_select.json`、`config/States_phiss_trajectory.json`、`config/audit/` 目录，以及断点处后续的配置文件、输出目录等到与 `main_pwagent.sh` 同目录的 `backup_resume_{rd}/attempt_{id}` 目录下（以免直接覆盖），然后将这些记录文件、配置文件、输出目录同步退回到断点续接处。

