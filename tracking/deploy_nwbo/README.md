# NWBO 单轨迹部署

当前入口使用 `wbc_g1_ctrl_measured_entry`。从 Holosoma 进入跟踪时，控制器先冻结动作进度，等待实测关节角、姿态和速度连续稳定 0.35 秒，再从首帧开始播放。A503 的实验迈步方案在仿真中失稳，部署配置未加载该方案。A503 的实机摔倒问题仍待解决，请勿在实机上重试该动作。

库中包含 130 条原始参考和 6 条原速手臂修正版。下列 95 条仿真通过和 41 条人工放行的记录来自旧控制器。新版的离线预检记录见 preflight.json。

逐条记录见 [部署清单](release.csv)，包含参考 SHA-256、仿真结果、放行方式、故障原因和原始日志。自碰仅记录。

## 从项目根目录启动

本机有线口为 `enp7s0`。接通 G1 有线链路后，每次启动一条。

```bash
.venv/bin/python tracking/deploy_nwbo/run.py real --network enp7s0 --clip dance_basic_cross_turn_360_R_001__A306
```

点按 `L2 + ↑` 进入标称位置保持，显示 `nominal position hold ready` 后点按 `L2 + ←` 启动 Holosoma。显示 `zero-speed stand settled` 后点按 `R2 + A` 并松开。动作正常完成后自动回到 Holosoma 零速站立。`L2 + B` 可进入被动阻尼。

## 十条简单动作连续选播

在项目根目录启动一次，数字指定首选轨迹。省略参数可查看编号。

```bash
bash tracking/deploy_nwbo/simple10.sh 1 real --network enp7s0
```

首次按上述顺序进入 Holosoma。每次播放完成并再次显示 `zero-speed stand settled` 后，点按 `R2 + A` 从头重播当前动作。点按 `R2 + 十字键右` 选下一条，看到动作名后松开两键，再按 `R2 + A` 播放。第 10 条之后回到第 1 条。

## 六条快转

| 动作 | 所选版本的闭环结果 |
| --- | --- |
| `dance_basic_cross_turn_360_R_001__A306` | 通过 |
| `dance_basic_cross_turn_360_R_002__A308` | 仿真失败，人工放行 |
| `dance_basic_cross_turn_full_R_002__A308` | 仿真失败，人工放行 |
| `dance_basic_cross_turn_full_R_001__A309` | 仿真失败，人工放行 |
| `hurry_idle_hurry_turn_360_003__A171` | 通过 |
| `hurry_idle_hurry_turn_360_003__A169` | 通过 |

列出全部轨迹或运行单轨迹离线预检。

```bash
.venv/bin/python tracking/deploy_nwbo/run.py list
.venv/bin/python tracking/deploy_nwbo/run.py preflight --clip dance_basic_cross_turn_360_R_001__A306
```

[预检记录](preflight.json) 包含整库检查和单轨迹 Holosoma 回站配置检查。此发布目录使用同一工作区的 `native/build/wbc_g1_ctrl_measured_entry` 和 Holosoma 模型。
