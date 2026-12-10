# NWBO 单轨迹部署

## 500 条筛选轨迹：先 sim2sim，再 sim2real

策略包 `policy_v4full_div500`：v4 全量轨迹策略（update 22876），参考库是从训练语料中挑出的 500 条开头和结尾都静止、站直的轨迹，按 10 类编号（见 [div500_list.txt](div500_list.txt)）。sim2sim 与 sim2real 使用同一策略包、同一入场和交接配置，只有起步不同：仿真没有吊架，由 Holosoma 直接从 Passive 接管；实机先在吊架上做标称位置保持。

| 编号 | 类别 |
|---|---|
| 001–010 | combat |
| 011–081 | dance |
| 082–102 | exercise |
| 103–166 | gesture |
| 167–235 | idle |
| 236–291 | injured |
| 292–331 | jog_run |
| 332–401 | jump |
| 402–433 | manipulate |
| 434–500 | walk_turn |

笔记本首次准备（策略包已在仓库中）：

```bash
git pull
bash build.sh
NWBO_TRACKING_BUNDLE=$PWD/tracking/deploy_nwbo/policy_v4full_div500 .venv/bin/python tracking/deploy_nwbo/run.py qualify
```

`qualify` 在本机重做 C++ 一致性检查和 500 条预检，并把策略包绑定到本机编译的控制器。重新编译控制器后需再运行一次。

每条轨迹的流程，以 292 号为例：

```bash
bash tracking/deploy_nwbo/div500.sh 292                 # 1. sim2sim，看完关闭窗口
bash tracking/deploy_nwbo/div500.sh 292 real enp7s0     # 2. sim2real
```

sim2sim 抽查：292 号完整回到 Holosoma；122 号在动作中倒地。500 条未做全量仿真筛查，实机前请先看同编号的 sim2sim。

实机操作：点按 `L2 + ↑` 进入标称位置保持，显示 `nominal position hold ready` 后点按 `L2 + ←` 启动 Holosoma；显示 `zero-speed stand settled` 后点按 `R2 + A` 并松开，跟踪从第 0 帧开始。播完后跟踪器在末帧最多再平衡 1 秒（身体平稳即提前），随后 Holosoma 以 0.5 秒混合无条件接管。`L2 + B` 进入被动阻尼。

`bash tracking/deploy_nwbo/div500.sh 292 preflight` 只做离线配置检查，不连机器人。

## 136 条旧库

`policy/` 仍是原 v3 跟踪器，入场与交接配置同上。

入场方式为直接入场：Holosoma 站稳后按 `R2 + A`，跟踪器从实测站姿接管，参考从第 0 帧开始播放，不经过首帧准备、0.35 秒稳定门槛和首帧关节距离拒绝。播完后跟踪器在末帧最多再平衡 1 秒，随后 Holosoma 以 0.5 秒混合无条件接管。超出关节硬限位的目标被夹到限位以内继续运行，不再停机；实测关节超出硬限位也不再停机。加 `--legacy-entry` 可回到旧的首帧准备流程。

控制器使用本工作区 `bash build.sh` 编译出的 `native/build/wbc_g1_ctrl`。更换策略或重新编译后运行 `run.py qualify`，它会重做 C++ 一致性检查和整库预检，并把策略包绑定到本机控制器。

库中包含 130 条原始参考和 6 条原速手臂修正版。逐条旧记录见 [部署清单](release.csv)，来自旧控制器和 v3 策略。

## 从项目根目录启动

本机有线口为 `enp7s0`。接通 G1 有线链路后，每次启动一条。

```bash
.venv/bin/python tracking/deploy_nwbo/run.py real --network enp7s0 --clip dance_basic_cross_turn_360_R_001__A306
```

点按 `L2 + ↑` 进入标称位置保持，显示 `nominal position hold ready` 后点按 `L2 + ←` 启动 Holosoma。显示 `zero-speed stand settled` 后点按 `R2 + A` 并松开，跟踪立即从第 0 帧开始。动作正常完成后自动回到 Holosoma 零速站立。`L2 + B` 可进入被动阻尼。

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

列出全部轨迹、运行单轨迹离线预检、重新绑定控制器，或做完整入场流程的闭环仿真。

```bash
.venv/bin/python tracking/deploy_nwbo/run.py list
.venv/bin/python tracking/deploy_nwbo/run.py preflight --clip dance_basic_cross_turn_360_R_001__A306
.venv/bin/python tracking/deploy_nwbo/run.py qualify
.venv/bin/python tracking/deploy_nwbo/run.py sim --clip idle_vigilance_loop_R_001__A503
```

`sim` 使用真机配置：Passive → Holosoma 站稳 2 秒 → 直接进入跟踪 → 播完回到 Holosoma 并保持 3 秒，结果写入 `tracking/logs/direct_entry/`。仿真里没有吊绳，所以由 Holosoma 直接从 Passive 接管站立，代替真机上吊着完成的标称位置保持。

更换策略：用 `install_policy.py <build_tracking_cpp 输出目录>` 替换 ONNX、配置、导出报告和一致性数据，再运行 `run.py qualify`。

[预检记录](preflight.json) 包含整库检查和单轨迹 Holosoma 回站配置检查。此发布目录使用同一工作区的 `native/build/wbc_g1_ctrl_measured_entry` 和 Holosoma 模型。
