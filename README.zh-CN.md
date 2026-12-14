# Tandem-TA 论文代码

论文代码已在 [GitHub](https://github.com/mingxiaojun/Tandem-TA) 公开。论文对应的代码版本为 [提交 `dcd5a50`](https://github.com/mingxiaojun/Tandem-TA/tree/dcd5a5075d8ec252d4fcbbf47cb622e61fa1e16c)。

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

## 公开范围与许可

仓库公开了模型实现、固定站点划分和评估脚本。各项实验所需的外部输入见[复现说明](docs/paper_reproduction.md)。

本项目尚未授予统一的代码许可。许可状态及第三方权利说明见 [LICENSE_STATUS.md](LICENSE_STATUS.md) 和 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
