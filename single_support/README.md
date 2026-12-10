# DDC-NWBO 单腿动作跟踪部署

## 当前部署候选：NWBO-DDC 24k（2026-12-10）
默认策略已切换至 `policies/swinglinks3_24000_all1800_selected10`；旧 R4 仅在明确指定策略路径时可用。编号见 `latest24000_top10.tsv`。从本目录执行：

```bash
bash sim2sim/play_top10.sh 1
bash sim2sim/play_top10.sh 6
bash sim2real/play_top10.sh 1 --preflight
```

24k 的 DDC 参考完成后直接切入 Holosoma 零速站立。10 条本机 C++/MuJoCo 回环均在 40–61 ms 内完成切换，并在记录末段保持双脚稳定支撑至少 3 秒。完整动作验收通过 1、6 两条。2、4、5、7、8、9、10 在切换前有手臂与躯干接触，3 在抬脚阶段有摆动脚受力。整组实机入口仍要求十条全部通过。逐条数据见 [回站记录](../verification/ddc_24000/direct_return/handoff.tsv)。

## 历史 R4-8000 实验记录（非当前默认）

以原全库 NWBO R4 第 8000 次环境迭代的同一 actor 为默认。共 30 个独立源动作通过本机原生 MuJoCo + C++ DDS 全程回放，从中选定 20 个不同原始动作（左、右支撑各 10）。选定动作均完成参考、无跌倒、无非法触地或手臂躯干碰撞、回站保持至少 5.9 秒。逐条数据见 selected20.tsv；原始筛查及旧严格验收结果见 logs/screen_reviewed_raw.tsv 和 logs/strict_review.json。

- policies/r4_8000_selected20 是统一仿真播放包，保留每条动作原实测场景的 SHA-256 映射。
- policies/r4_8000_group_a 与 group_b 为实机接口的 10 动作组，使用同一 policy ONNX。正式实验仅要求一个合格的10动作组（左5、右5）；优先 A 组，B 组仅备用。
- 20 条全部通过合并后的 Sim2Sim 和 Sim2Real 离线预检。选定左右各一条合并后再次进行真实闭环，均通过。

## Sim2Sim

从本目录执行：
```bash
bash sim2sim/run_ddc.sh --policy-dir policies/r4_8000_selected20 --clip sample_left_5924_mj
bash sim2sim/run_ddc.sh --policy-dir policies/r4_8000_selected20 --clip sample_right_8511_mj
```

任意替换为 selected20.tsv 对应的 clip 名。无显示器时加 --headless --duration 30，控制器和 plant 均使用独立 DDS 回环域。

## Sim2Real

先离线验证：
```bash
bash sim2real/run_ddc.sh --policy-dir policies/r4_8000_group_a --clip sample_left_5924_mj --preflight
```
2026-12-10：A 组 10 条按实际 Holosoma 稳定回站标准全部完成当前 C++/DDS 生命周期回环。验收使用实际双脚承重、连续 3 秒站立、原 Holosoma 姿态/速度门槛、参考完成、无跌倒/碰撞/控制故障；固定 0.08 rad 名义姿态误差改为诊断指标。旧严格报告保留，不改历史结果。新的报告位于 `policies/r4_8000_group_a/params/lifecycle_validation.json`，绑定当前二进制、模型与配置，实机入口 dry-run 和离线预检通过。B 组仅备用，未取得新资格。运行时急停、控制权检查、PD、力矩限制未修改；真实运动仍由现场操作者进行。

从本目录启动已验收 A 组：
```bash
bash sim2real/run_ddc.sh --policy-dir policies/r4_8000_group_a --network enp7s0 --clip sample_left_5924_mj --real-robot
```

**实机顺序（2026-12-10 更新）**：
1. 现场保护条件和原有实机准入检查通过后启动程序，进入 Passive。
2. L2+↑ 进入 Holosoma 零速度 RL 站立（内部状态 FixStand，禁止行走）。如果吊装时仅上肢放松姿态超出直接 RL 入场范围，程序在原有保护下执行约2秒受控准备；原 Holosoma 入场条件满足并保持0.5秒后才启动策略。准备期间仍由吊架承重，不要松绳。
3. 等待 `zero-speed stand settled`，由现场人员确认实际站立稳定、保护吊架仍可防坠，再调整吊绳。该日志仅表示控制器姿态/速度门槛通过，不是自动解吊指令。
4. 松开按键，重新按 R2+A，经过站立到 DDC 的原有门槛后自动播放选定参考。
5. 参考及训练内回站段结束后自动切换到同一 Holosoma 零速度 RL 站立（内部状态 HolosomaLoco，同样禁止行走），无需按键。
6. R2+← 仍可请求受保护的手动回站；L2+B 为阻尼停止，停止前确认吊架承重。实机控制器 CSV 自动写入 logs/ddc_cpp_real/<本次试验>/controller.csv。

候选和大体积日志保留在本机，上传包只包含选定的 20 条及其 A/B 组、验收记录。硬件运行及 ARM 实际控制周期未验证。
