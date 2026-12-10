# H2 · NWBO 上肢协调实验

源策略为 H2 的 `model_12499.pt`，下肢 actor 输入 147 维、输出 12 维，另外 17 个腰臂关节跟踪脚本。NWBO 映射与 ONNX 推理资产位于 policy/，上肢参考及 0.1、0.2、0.3 s 的未来目标使用训练时同一种构造。

## 四个实机实验入口

激活上层 walking README 中的部署 Python 环境，进入本目录。下列网卡 eth0 为示例，应使用机器人主机实际 DDS 网卡。L2+↑ 进入插值站立，站稳后 R1+A 接管；使用吊架和遥控器急停。策略接管后先名义姿态准备，再执行 20 s 原参考，最后平滑回归名义上肢姿态并继续控制站立/速度指令。L2+B 进入阻尼。

```bash
# F1 静站腰扭
bash sim2real.sh eth0 --family F1 --max-vx 0
# F2 静站摆臂
bash sim2real.sh eth0 --family F2 --max-vx 0
# F3 静站腰肩联合
bash sim2real.sh eth0 --family F3 --max-vx 0
# F3 行走，左摇杆向前，最高 0.5 m/s
bash sim2real.sh eth0 --family F3 --max-vx 0.5
```

每次只运行一个控制器。H2 已共用 H1 的新版固件交接和急停监测，控制权检查通过后终端输入 H1，随后按本节遥控键。用 --sample 0、1、2、3 选择参考参数样本。--warmup-s 默认 4 秒、--return-s 默认 3 秒。实机输入为遥控器，仿真注入 twist-file 仅允许隔离的非零 DDS 域和 lo 接口。

## 仿真与日志

```bash
python play.py --family F1 --vx 0
python play.py --family F2 --vx 0
python play.py --family F3 --vx 0
python play.py --family F3 --vx 0.5
```

实机运行记录保存在 logs/ 下，支持 --log-dir 指定每次试验目录。日志含 29 个关节实际位置、速度、目标，IMU 四元数/角速度、12 维 actor 输出、17 维上肢参考和 51 维预览、参考和测得的全身航向、阶段和时间。足底位置、航向和支撑期力矩应由外部测量设备提供。另记录29关节估计力矩和温度、IMU加速度、wall_time 系统时间、单调时间及 LowState tick，便于对齐仪器数据。

本机测量支持同一份冻结模型的离线一致性检查，独立 DDS 回环用 test_loopback.py。实物试验在 G1 主机执行，数据待采集。

## 回环验收

四组官方 G1 MuJoCo + Unitree SDK 闭环运行均完整经过准备、20 s动作、3 s归位和站立保持，无跌倒、无保护触发。F3行走前进11.61 m，整次回放横偏0.038 m。新增仪器日志后的F1复测通过。数据见 loopback/。
