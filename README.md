# Unitree G1 · NWBO 三任务部署

2026-12-09。包含三类任务的 ONNX 模型、运行代码、仿真场景和共享控制器。

| 任务 | 目录 | 策略 |
|---|---|---|
| 速度行走 | walking | NWBO 15999（默认），12499（备选） |
| 上肢协调 | upper_body | H2/N1a NWBO 12499，F1 腰扭、F2 摆臂、F3 腰肩联合及行走 |
| 全身跟踪 | tracking | NWBO SuperMimic v3，+19058 更新，136 条已通过动作 |
| 单腿跟踪 | single_support | R4 8000，同一权重筛选 20 段，左/右各 10 |

## 编译

Ubuntu C++ 依赖：

```bash
sudo apt install build-essential cmake libboost-program-options-dev libeigen3-dev libyaml-cpp-dev libfmt-dev libssl-dev zlib1g-dev libglfw3-dev
```

先按 [walking/README.md](walking/README.md) 安装并激活 Python 3.11 环境。本机编译：

```bash
bash build.sh
```

G1 主机使用对应 CPU 架构的二进制。上传新解压目录后执行：

```bash
bash build.sh --real-only
bash preflight.sh
```

包内提供 Unitree SDK2、ONNX Runtime 1.22.0 的 x86_64 和 aarch64 库。若系统没有 SDK2，构建脚本将它安装至 native/sdk-local。C++ MuJoCo 仿真库为 x86_64 版本。如需 ARM 仿真，准备对应架构的 MuJoCo 3.3.6 SDK，以 MUJOCO_SIMULATE_ROOT 指定其布局（mujoco/include、lib、simulate）。本机验收为 Linux x86_64，ARM 主机编译和实际控制周期仍需复测。

## 运行和结果

- [行走](walking/README.md)
- [上肢协调](upper_body/README.md)
- [全身跟踪](tracking/README_zh.md)
- [单腿跟踪](single_support/README.md)

实机 DDS 网卡名称可以用 ip -br link 查看。每次只运行一个低层控制器，实验需吊架及急停。实机验收基于当前权重及实际编译的程序。

共享控制器编译及 5 项核心测试记录在 verification/，任务闭环结果在各任务目录。preflight.sh 全程离线，复核行走两份策略、重新登记实际 C++ 跟踪控制器的一致性结果并核验单腿策略接口。

本机原生回放结果：

- 行走：15999 和 12499 两个候选均完成 DDS 闭环，默认 15999。
- 全身跟踪：额外实测 241 个不同高动态候选，125 个完整通过（61 快速转向、59 跳跃/跳转、5 旋转/枢转），无非法地面接触及手臂躯干接触；共 58 个动作家族。参考躯干 yaw 角速度 RMS 中位数 2.113 rad/s、最大值 5.107 rad/s。加入此前 11 个通过动作后，统一播放库共有 136 条。逐条试验与失败记录见 tracking/expanded_trials.csv，结果口径见 tracking/expanded_release.json。
- 单腿：从同一 R4 8000 模型的实际闭环结果中筛出 20 个独立原始动作，左、右支撑各 10 个，全部完成并回到双脚支撑站立。每条的站立保持超过 5.9 秒，未出现其他部位地面接触或手臂与躯干碰撞。逐条结果见 single_support/selected20.tsv。旧实机完整生命周期验收还包含支撑脚滑移及全部关节终态姿态，尚未通过，实机启动入口保留原验收校验。

可用 bash pack.sh 生成上传用压缩文件。编译缓存、大型逐帧评测日志留于训练机；目标主机在解压后重新编译。
