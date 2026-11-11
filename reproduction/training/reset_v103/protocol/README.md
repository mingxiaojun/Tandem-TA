# 重置实验冻结入口

固定112个GHCNh站点ID永久留出，447个开发ID；40个空间分区均覆盖，海拔层配额43、36、30、3。全部时次按固定身份隔离。

- 科学协议：FROZEN_PROTOCOL.md。
- 机器协议：protocol.json。
- 完整角色：stations/station_roles.csv；永久名单：stations/permanent_holdout_20pct.csv。
- 同址和近邻防泄漏目录：stations/regional_catalog_role_guard.csv。
- 分布核查：stations/balance_by_elevation_and_space.csv及station_distribution.pdf。
- 来源、抽样代码、校验和：inputs、freeze_stations.py、FROZEN_MANIFEST.json。

在项目根目录执行 `python reset/grs_holdout20_v1/verify_freeze.py` 检查冻结文件及身份隔离。此检查不训练模型，不验证CUDA或NCCL。

当前状态是名单与设计冻结，训练代码仍待接入新角色限制、A_eq输入、物理尺度C、RMSE选模和最终测试开关。不要使用旧六模型单种子提交脚本启动本轮实验。全部重训及重型推理在服务器完成。

原始观测未拆除或删减。训练入口必须使用开发允许名单；存放在源目录不代表允许进入训练。旧站点合同只作为来源审计保留，旧的逐时次输入/留出身份不适用于本轮。
