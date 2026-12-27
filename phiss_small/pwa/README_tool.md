# 关于tool的说明

`main_single.sh` 和 `main_combine.sh` 现在额外接收 `--backend tf_pwa|fast` 和 `--gpus 0,1`，对应环境变量 `PWA_BACKEND`、`PWA_GPUS`。默认仍走下文的原版 tf-pwa 路径。`fast` 支持本项目 phiss 配置，保留相同的 YAML、扫描清单和输出目录结构，按模型跨卡分配。使用示例与验证结果见 [README_pwagent.md](README_pwagent.md)。

1. `run_fit_witherr_fs.sh` 接收6个命令行传入参数（不传入环境变量或"$1"参数）：  
    --tf-pwa-root（对应 `TF_PWA_ROOT`，默认为 `"/home/inituser/Workspace/pwa312/tf-pwa/"`）  
    --python-bin（对应 `PYTHON_BIN`，默认为 `"python"`）  
    --channel（对应 `CHANNEL`，默认为 `"phiss"`）  
    --states-file（对应 `STATES_FILE`，默认为 `"/home/inituser/Workspace/pwa312/phiss_small/pwa/config/States_phiss_fix.yaml"`。如果文件不存在则报错。后续应当直接读取该yaml文件，不要复制粘贴为新的 `States.yaml`）  
    --output-dir（对应 `OUTPUT_DIR`，默认为 `"/home/inituser/Workspace/pwa312/phiss_small/pwa/output/"`。如果目录不存在则创建新目录，如果无法创建新目录则报错）  
    --print-iter（对应 `PRINT_ITER`，默认为 `100`）  
   优先级为：命令行参数>环境变量>文件内默认值。  

2. `main_single.sh` 调用 `run_fit_witherr_fs.sh` 对--states-file进行拟合，拟合日志在--output-dir下输出为 `fit.log`。最终目录结构示例为：  
```
/home/inituser/Workspace/pwa312/phiss_small/pwa/output/
├── error_matrix.npy
├── error_matrix.txt
├── final_params.json
├── fit.log
├── fit_frac.csv
├── fit_frac_err.csv
└── figure/  # legend.png 为一维谱图共享图例
```

3. `main_combine.sh` 接收7个命令行传入参数：  
    --tf-pwa-root（对应 `TF_PWA_ROOT`，默认为 `"/home/inituser/Workspace/pwa312/tf-pwa/"`）  
    --python-bin（对应 `PYTHON_BIN`，默认为 `"python"`）  
    --channel（对应 `CHANNEL`，默认为 `"phiss"`）  
    --all-file（对应 `ALL_FILE`，默认为 `"/home/inituser/Workspace/pwa312/phiss_small/pwa/config/States_phiss_all.yaml"`）  
    --fix-file（对应 `FIX_FILE`，默认为 `"/home/inituser/Workspace/pwa312/phiss_small/pwa/config/States_phiss_fix.yaml"`）  
    --jobs-root（对应 `JOBS_ROOT`，默认为 `"/home/inituser/Workspace/pwa312/phiss_small/pwa/jobs/"`）
    --print-iter（对应 `PRINT_ITER`，默认为 `100`）  
   优先级为：命令行参数>环境变量>文件内默认值。  
   运行结束后，在两个方向各写一份 `significance.json`，并将各态的名义局部显著性写入对应变体的 `fit.log` 和 `significance.json`。原版和快速版均采用 TF-PWA 双侧高斯换算。缺失有效拟合、反向 NLL 差和非正自由参数差会标记待复核。谱图不显示内嵌图例，独立的 `figure/legend.png` 仅适用于该模型。

   `main_combine.sh` 首先以--fix-file为基准组合，结合--all-file执行一轮增删态扫描拟合。先统一生成配置文件（目录名不要时间戳），再逐个组合调用 `run_fit_witherr_fs.sh` 进行拟合，拟合日志在对应的 `combo_*` 文件夹下输出为 `fit.log`。最终目录结构示例为：  
```
/home/inituser/Workspace/pwa312/phiss_small/pwa/jobs/
├── job_phiss_add/
│   ├── combos.txt
│   ├── combo_0000/
│   │   ├── config_phiss.yaml
│   │   ├── Resonances.yaml
│   │   ├── States.yaml
│   │   ├── fit_witherr_fs.py
│   │   ├── run_fit_witherr_fs.sh
│   │   │
│   │   ├── error_matrix.npy
│   │   ├── error_matrix.txt
│   │   ├── final_params.json
│   │   ├── fit.log
│   │   ├── fit_frac.csv
│   │   ├── fit_frac_err.csv
│   │   └── figure/
│   ├── combo_0001/
│   ├── combo_0002/
│   ├── ...
│   └── ...
└── job_phiss_drop/
    ├── combos.txt
    ├── combo_0000/
    ├── combo_0001/
    ├── combo_0002/
    ├── ...
    └── ...
```
