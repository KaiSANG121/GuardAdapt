# GuardAdapt

2026-12-17 源码快照。收录 NexArm 真机流程与 GuardAdapt 最终封存仿真。两条线使用同一份 guard_adapt 源码。仓库保留原有相对路径，便于对照工作站和服务器上的文件。

## 真机 · NexArm 抽屉任务

| 阶段 | 入口 | 用途 |
|---|---|---|
| 最新评估 | [12 月 17 日 run.py](outputs/nexarm_day_v09_only10_20261217/run.py) | DayB2_09 单模型，10 个 OOD 点位，冻结适配器 |
| 候选校验 | [frozen.py](outputs/nexarm_day_v09_only10_20261217/frozen.py) | 检查候选、权重和来源记录 |
| 前一轮对照 | [12 月 15 日配对评估](outputs/nexarm_day_v09_eval_20261215/) | Base 与适配模型对照，勿与单模型运行混合统计 |
| 短纠正 | [采集与更新](outputs/nexarm_short_collect_20261215/) | 包含 b2pool、interepisode、质量检查等模块 |
| 推理和监控 | [真机服务](real_robot/serve_nexarm_pi05.py) · [监控器](real_robot/nexarm_monitor.py) | π0.5 服务、适配器与监控代码 |

outputs 下只保留相关实验的源文件及最新入口原始校验清单。工作站依赖版本为 lerobot-nexarm 1c34c47ad49d139c7d2aa6118d80d2aebb69ecf1、openpi 215abfb217dbac7d5f1273282331b9b1866c0479。未收录第三方仓库、权重、设备参数文件、录像、图像、计划表、试验记录和凭据。

最新入口的 SHA256SUMS 保留原始 15 项，包括两个本地 CSV 和两张参考图。11 个代码文件已校验。缺少本地材料时，原启动器会拒绝运行。保留这些检查。脚本会引用工作站绝对路径，勿用真机入口做仓库验证。

## 仿真 · 最终封存评估

- [最终执行入口](guard_adapt/v4_sealed_v2/hw_replay_ram/driver.py) 包含共享 GPU 条件下的仿真评估、审计与最终锁写入。这里的 hw 指仿真硬件环境。
- [冻结代码](guard_adapt/v4_sealed_v2/frozen/) · [评估协议](guard_adapt/v4_sealed_v2/registration.py) · [报告生成](guard_adapt/v4_sealed_v2/report.py) · [表格](guard_adapt/v4_sealed_v2/wire/tables.py)
- [原始 v4 开发版本](guard_adapt/v4/) 和 [v3](guard_adapt/v3/) 保留原始依赖。p2c、libero_probe 只收录相关支持代码。未收录通用 RoboDojo 仓库。
- 最终锁状态为 SEALED_EVALUATION_COMPLETE。注册协议、EGL 与 RAM 修订文件均经最终锁摘要核对，三份实现清单的 12、12、6 项均与归档源码吻合。未重新执行封存评估。

## 后续调度优化

[development/v42](development/v42/) 单独保存后续调度补丁、测试及隔离脚本。原始 v4 目录未应用补丁。脚本依赖独立部署目录、校验清单与挂载环境。不要将它们直接覆盖到历史运行目录。

## 离线校验

在仓库根目录使用 Python 3.11 或更高版本执行 `python3 -B verify_sources.py`。只读取本地文件，校验 [SHA-256 清单](provenance/) 和 Python 语法，不导入实验模块，不连接设备。该验证只覆盖源码一致性。重建实验仍需原始运行环境、外部模型、授权数据及对应协议材料。
