# NWBO G1 指令行走

本目录为 29-DoF Unitree G1 行走策略的独立部署包。策略观测 113 维、动作 29 维，控制步长 20 ms。模型已导出为 CPU ONNX，不依赖训练环境。默认使用 15,999 次更新的低腰部抖动检查点，原 H1 12,499 次版本可选。各组模型元数据含源权重 SHA-256；绝对源路径仅作溯源，部署时不读取训练权重。

## 环境与构建

用 Python 3.11 建立独立环境（MuJoCo 二进制场景要求与模型生成版本 3.10.0 一致）。Linux/ARM64 安装这些库时，应使用目标架构的发行包；本地测试使用 Linux/x86_64。若 cyclonedds 需要源码构建，应先在目标环境安装 CycloneDDS 0.10.2 C 库，并将 CYCLONEDDS_HOME 指向它的安装前缀。Unitree SDK2 Python 源码随包提供。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps ./vendor/unitree_sdk2_python
bash build.sh
bash preflight.sh
```

build.sh 编译 Python 字节码及验证运行依赖。preflight.sh 在本机 CPU 上验证两个策略的观测、动作和目标角度与训练端参考数据一致，全程无 DDS。可用 PYTHON=/path/to/python 指定已有环境的解释器。

## Sim2Sim（独立回环 DDS）

```bash
bash sim2sim.sh --domain 171 --out logs/loopback/model_15999
WALK_POLICY=model_12499 bash sim2sim.sh --domain 172 --out logs/loopback/model_12499
```

运行约 60 秒。测试开始会用悬挂模型完成站立和策略接管，撤掉悬挂后进行直行、边走边转、原地转向、横移和停止。官方 G1 29-DoF MuJoCo 模型随包提供。

## Sim2Real

在直连 G1 的笔记本上，从交接包根目录执行以下只读检查。它打印 DDS 端点、收到的 LowCmd 消息数和固件查询结果，并对 100 帧新鲜 LowState 做推理。策略输出直接丢弃。

```bash
source verification/laptop_20261209/env.sh
WALK_POLICY=model_15999 bash walking/sim2real.sh enp7s0 --read-only
```

现场吊架承重、人员清场、操作者完成正规控制权交接后，用下面的入口启动。程序先验证运动服务已释放，检查同一 G1 的 LowState 写端与 LowCmd 读端，检测静默和活动的竞争写端。操作者输入 H1 后，程序重新查询并检查 CRC、状态新鲜度、机型、PR 模式、温度及遥控器松键状态。创建写端后还须确认 DDS 实际匹配，才开始 PASSIVE 阻尼发布。

```bash
WALK_POLICY=model_15999 bash walking/sim2real.sh enp7s0
```

2026-12-10 升级后的固件含独立 emergency_stop 服务。程序核对其同一 DDS participant 下的 LowCmd 和急停事件发布端、与 LowState 的同机关系及服务状态。确认独立急停连接、无未知写端/实际竞争指令、现场调试状态与 MotionSwitcher 释放后才允许交接。若模式仍为 ai，仅在所有前置条件通过且现场操作者明确输入 RELEASE 时调用一次官方释放接口，再限时只读复核。运行中收到官方急停事件、外来 LowCmd、未知写端或监测超时时，程序停止发布并退出，由现场吊架保护机器人。监测以 DDS 增量发现缓存更新端点，200 ms 超时保护保持不变。

L2+↑ 进入站姿插值，稳定吊架承重后 R2+A 接管策略。左摇杆控制平移，右摇杆控制转向。L2+B 停止并进入阻尼。完整保护条件见 g1_walking_runner.py，运行日志存入 logs/。

## 版本来源与离线结果

- model_15999：源 SHA-256 28adc930b0679f92d773e9cecad8b305b1e86ec3d129666a71f808152597931b。
- model_12499：源 SHA-256 0e6dacede7b1175b442043a95b15f81b1fe400e77b973f701657818b4268ebfc。
- 200 帧一致性误差及回环结果在 logs/ 下。Linux/ARM64 实机主机上的 ONNX Runtime、MuJoCo 加载和控制周期仍需执行本机预检及现场验收。
