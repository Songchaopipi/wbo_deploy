# 笔记本实测流程（2026-12-10）

每条动作先看 sim2sim，再用同一编号上实机。两个任务都在仓库根目录运行。

## 首次准备

```bash
git pull
bash build.sh
NWBO_TRACKING_BUNDLE=$PWD/tracking/deploy_nwbo/policy_v4full_div500 .venv/bin/python tracking/deploy_nwbo/run.py qualify
```

`qualify` 把全身跟踪策略包绑定到笔记本上编译的控制器（重新编译后需再运行一次）。

## 全身跟踪：NWBO v4 全量策略 · 500 条

```bash
bash tracking/deploy_nwbo/div500.sh 292                 # sim2sim
bash tracking/deploy_nwbo/div500.sh 292 real enp7s0     # sim2real
```

编号与类别见 [div500_list.txt](tracking/deploy_nwbo/div500_list.txt)，说明见 [tracking/deploy_nwbo/README.md](tracking/deploy_nwbo/README.md)。
实机：`L2 + ↑` 标称位置保持 → `L2 + ←` Holosoma → `zero-speed stand settled` 后 `R2 + A` 跟踪 → 播完自动回 Holosoma；`L2 + B` 被动阻尼。

## 单腿 DDC：6000 代 · 40 条（sim2sim 已验，实机待测）

```bash
bash single_support/ddc6000_40/play.sh 33               # sim2sim
bash single_support/ddc6000_40/play.sh 33 real enp7s0   # sim2real
```

说明见 [single_support/ddc6000_40/README_zh.md](single_support/ddc6000_40/README_zh.md)。实机模式目前会因缺少十条 C++ 生命周期报告被拒绝，见该文件末尾。

## 本次控制器改动

- 跟踪：Holosoma 站稳后直接入场；播完末帧最多再平衡 1 秒，随后 Holosoma 以 0.5 秒混合无条件接管。
- 安全：超出关节硬限位的目标夹到限位以内继续运行；实测关节超出硬限位不再停机。其他停机条件（倾斜、角速度、关节速度、温度、通信超时）不变。
