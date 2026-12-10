# NWBO-DDC 6000 代 · 40 条单腿动作

状态：**40 条 sim2sim 已验，实机待测。**

策略包 [policies/ddc6000_diverse40](../policies/ddc6000_diverse40) 是 6000 代 DDC 策略（来源 `tase_WBO_RL_quiet_arms` 的 `library1800_ckpt6000_top20/diverse40/preview_bundle`），包含 40 条动作。编号与清单见 [playlist40.txt](playlist40.txt)、[playlist40.csv](playlist40.csv)，选取说明见 [README_selection_zh.md](README_selection_zh.md)。

2026-12-10 在本仓库的 C++ 控制器（`native/build/wbc_g1_ctrl`，profile `native/config/ddc_wbo_recovery/controller.yaml`）上复测：40 条 C++ MuJoCo 闭环全部通过原生遥测检查，完成动作并回到 Holosoma 站立，末态骨盆高度 0.767–0.768 m。

## 每条动作的流程

在仓库根目录运行，同一编号先看 sim2sim，再上实机：

```bash
bash single_support/ddc6000_40/play.sh                  # 列出编号
bash single_support/ddc6000_40/play.sh 33               # 1. sim2sim（MuJoCo 窗口）
bash single_support/ddc6000_40/play.sh 33 real enp7s0   # 2. sim2real
bash single_support/ddc6000_40/play.sh 33 preflight     # 离线检查，不连机器人
```

实机按键：`LT + ↑` 进入 Holosoma 零速站立；站稳并确认吊架后松开按键，点按 `RT + A` 进入 DDC 并自动播放；播完自动回到 Holosoma 零速站立；`RT + ←` 手动回站；`LT + B` 被动阻尼。

注意：`sim2real/run_ddc.sh --real-robot` 对非默认策略包要求十条 C++ 生命周期报告（`params/lifecycle_validation.json`），本策略包尚无此报告，`real` 模式会在发出电机指令前被拒绝。是否为此包补报告或放行由作者决定。
