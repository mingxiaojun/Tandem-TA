# Tandem-TA：GitHub待上传代码

这个目录是独立整理的论文代码仓库。原项目、原数据和原结果均保留；当前没有创建远端仓库或执行上传。

## 先检查代码包

在本目录打开终端：

```powershell
python tools/check_release.py
python reproduction/fixed_splits/verify_package.py
python -m unittest discover -s tests -v
python tools/tandem_ta.py list
```

以上检查不需要GPU和真实气象数据，也不会启动训练。实际完成的测试见 `docs/VALIDATION.md`。

## 配置自己的路径

复制 `configs/paths.example.json` 为 `configs/paths.local.json`，填写外部数据、第一阶段资料和工作目录。JSON中的相对路径以该JSON所在目录为起点；命令参数中的相对路径以当前终端目录为起点。

```powershell
python tools/tandem_ta.py configure --paths configs/paths.local.json --dry-run
python tools/tandem_ta.py configure --paths configs/paths.local.json
```

先用 `--dry-run` 看清实际命令，再按 `docs/training.md` 启动。权重需要附上对应的原始 `run_config.json`；第一阶段资料、固定划分和第二阶段检查点必须匹配。不要把其他配置的权重改个文件名后使用。

原始资料、模型权重、完整场、缓存和本机路径配置不在仓库中。固定站点名单、布尔可用性和必要的小型评分表已保留。当前主配置为Single15，图10采用最终Single15 SNOTEL结果；旧FiveScale SNOTEL代码只供历史追溯。

## 如何找代码

- `tools/tandem_ta.py`：统一配置、准备、训练和推理入口。
- `reproduction/training/`：四套与原检查点哈希对应的冻结核心。
- `reproduction/fixed_splits/`：论文引用的固定划分、诊断路径和实现配置。
- `reproduction/analysis/`：RTMA、OI、覆盖度、地形和配对区间程序。
- `reproduction/snotel_single15/`、`reproduction/nosmooth_evaluation/`：最终两项独立评价源码。
- `reproduction/figures/fig01`—`fig10`：图件程序及外部输入说明。
- `paper_results/`：当前论文表格和原始精度的小型汇总表。
- `docs/paper_reproduction.md`：正文、补充材料与代码逐项对应。

历史分析脚本的目录约定和来源核验较严格。`tools/research_plan.py`可列出入口、生成路径迁移计划和独立工作副本，但不会替你准备全部外部资料或跳过身份校验。Direct-DL重训保留原历史收据门槛；这部分外部资料已在文档中说明。

## 上传边界

只上传这个 `Tandem-TA` 子目录。上一级的 `validation/`包含本地检查和原路径审计，不属于公开仓库。整理包中的ZIP也只包含本子目录。

本地已初始化Git并暂存文件，没有提交、远端或上传。如果所在磁盘不记录所有者信息，Git可能提示 `dubious ownership`。可对单次命令使用 `git -c safe.directory=<本仓库绝对路径> status`；不必为此放开所有目录。本次核验只对当前新仓库使用该参数，没有修改全局Git配置。

暂未指定项目许可证，未编造论文DOI、作者信息或仓库地址。实际公开前由作者确认许可证和第三方声明，并落实要开放的数据、权重或复现资产入口。正式仓库建立后，再将论文中的复现包引用更新为真实地址及对应版本。
