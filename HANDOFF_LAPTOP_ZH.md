# NWBO-RL · Unitree G1 笔记本实机交接
更新：2026-12-09。交给新窗口的第一份文档。目标：笔记本以网线直连 G1，独立运行 CPU ONNX 推理、编译 C++ 控制器、完成实机实验并保存可写入论文的原始日志。不需要训练机、GPU、原训练 conda 环境或模型数据集。所有物理动作由现场操作者确认，不远程自动启动。

## 0. 当前状态（务必先读）
|实验类别|冻结部署策略|当前状态|
|---|---|---|
|行走 H1|walking/policies/model_15999（累计16000更新，腰部稳定化）|200帧一致性与原生DDS回环通过；实机待验收|
|上肢 H2|upper_body/policy，model_12499|F1/F2/F3四工况回环通过；实机待验收|
|全身跟踪 H3|tracking/policy，v3 update_0019058|136条通过动作入库，C++一致性通过；真实入场/退场待验收|
|单腿 DDC|R4 8000，20条左右各10|仿真/离线通过候选；旧严格终态验收0/30，真实入口目前拒绝，需修复再验证，不能跳过|
|高速闭合曲线|NWBO15999、BASE-H9499、Dynamic9499；上肢H2|仿真素材已完成；实机仅有遥控指令入口，自动时间序列尚未接入且高速超出当前限幅，不能直接用仿真脚本驱动实机|
|论文对照|comparisons/ 下行走及上肢同预算策略|仿真备用；迁移后先做目标机回环与保护审查，未给出自动实机启动入口|

目标机只使用包内的 relative paths。controller.json 中原训练机绝对 checkpoint 路径是来源记录，不是加载要求。真实测试不是已完成；136条/20条是仿真筛选通过数量。

## 1. 笔记本安装（推荐 Ubuntu 22.04/24.04，x86_64）
在有外网时安装依赖。复制压缩包及 .sha256 到笔记本同目录，先校验再解压：
```bash
sha256sum -c g1_laptop_deployment_20261209.tar.gz.sha256
tar -xzf g1_laptop_deployment_20261209.tar.gz
cd g1_deployment
sudo apt update
sudo apt install build-essential cmake libboost-program-options-dev libeigen3-dev libyaml-cpp-dev libfmt-dev libssl-dev zlib1g-dev libglfw3-dev
# 确认系统已有 Python 3.11 及 venv 支持
python3.11 --version
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r walking/requirements.txt
python -m pip install --no-deps ./walking/vendor/unitree_sdk2_python
export PYTHON="$VIRTUAL_ENV/bin/python"
bash build.sh
bash preflight.sh
```
- Python依赖在 walking/requirements.txt 固定；CycloneDDS 0.10.2 如需源码安装，先安装对应C库并设置 CYCLONEDDS_HOME，不混用任意版本。
- 完整 build.sh 包含 x86 原生仿真 plant。只计算实机控制端可用 bash build.sh --real-only，但不具备全部本机 sim2sim 所需 plant。目标机每次重新编译后必须重做 preflight。SDK2 和双架构 C++ ONNX Runtime 随包，编译目录不随包。
- 若 notebook 为非Linux，建议先准备原生Linux系统；不要默认虚拟机/USB网桥的实时性。目标笔记本编译、CPU周期、DDS实际通信仍须现场验证。
- 无需SSH进机器人，也无需把整个训练机仓库传到机器人：控制进程运行在笔记本，通过以太网DDS发送。安装依赖时注意笔记本联网与G1隔离网络不要混用。

## 2. 网线与现场检查（不自动改网络、不发送动作）
连接 G1 网线，在笔记本查看实际物理有线网卡：
```bash
ip -br link
ip -br -4 addr
# 以下 eno1 只是示例，改为实际设备
export G1_NIC=eno1
ip -4 addr show dev "$G1_NIC"
cat "/sys/class/net/$G1_NIC/carrier"
```
G1 接口要求有线网卡 UP、有载波、192.168.123.x/24 同网段；按本机及机器人已有网络设置分配未占用地址，避免 IP 冲突。无线、lo、虚拟网卡不用于实机。实际机器人连接前先在无实机网络情况下完成离线检查和隔离DDS仿真。

## 3. 所有任务共同的执行顺序
1. 保护吊架及急停可用、清空周围活动区域，电池与电机温度在实验允许范围。
2. 现场确认 29-DoF G1（mode_machine=5）和实际有线接口。解除内置运动控制器前先准备吊架；同一时刻只有一个程序发布 rt/lowcmd。不得并行启动真实控制器。
3. 先零速度站立、观察腰部颤动和电机温度，再进入最小幅值动作。日志、现场录像、仪器时间同步均开启。任何异常立即使用原控制器遥控阻尼停止，吊架承担重量；阻尼不是稳定站立。
4. 仿真高速转向、跳跃或受扰结果不能直接作为硬件准入。不要放宽现有CRC、急停、限幅、姿态、温度或生命周期校验。
5. 每个工况结束停止当前进程，归档日志、确认机器人回到安全受保护状态，再切换实验。不要在旁边运行另一个真实DDS控制器。

## 3.1 修订后的现场顺序（2026-12-10）

现场以 `verification/laptop_20261209/现场实验与记录清单.md` 中 NWBO 优先的去重矩阵为准：固件后只读复核 → H2 F1/F2/F3 静站 → H1 5 m直行/转向 → H2 F3 前行 → H3 常规跟踪 → 已具备资格的 NWBO 专项及闭合曲线 → 对照策略。未准入专项不阻塞基础试验。同一策略、参考、指令、初态和测量条件的合格试次统一归档并供多项指标复用；备用检查点和附加参考仅在正式研究设计需要时采集。后续各节为任务接口及保护要求，实际顺序按修订矩阵执行。

## 4. H1 行走（默认15999）
先在隔离仿真域检查：
```bash
cd walking
bash sim2sim.sh --domain 171 --out logs/laptop_sim_15999
```
现场完成第2–3节之后，使用原入口：
```bash
bash sim2real.sh "$G1_NIC"
```
遥控：L2+↑ 进入站姿插值，HOLD 稳定后 R2+A 接管策略，L2+B 阻尼停机。左摇杆平移、右摇杆转向。默认前向0.6 m/s、后退0.3、横移0.3、偏航0.6 rad/s限幅。备选 H1 模型为 WALK_POLICY=model_12499（需独立验收）。

实验矩阵（先站立，再走）：静站腰部稳定性（复用验收日志）、5m直行和转向、转弯/航向恢复；外部扰动和低摩擦只在现场安全方案及机械保护下另行执行。实机保持当前已验收指令范围，不直接照搬高速仿真。定位/测力仪器仅用于记录，不进入 actor。建议每速度和方向重复、随机交替实验条件。

## 5. H2 上肢协调
```bash
cd ../upper_body
python play.py --family F1 --vx 0
```
仿真确认后按第3节执行原实机入口，每次单独运行：
```bash
bash sim2real.sh "$G1_NIC" --family F1 --max-vx 0
bash sim2real.sh "$G1_NIC" --family F2 --max-vx 0
bash sim2real.sh "$G1_NIC" --family F3 --max-vx 0
bash sim2real.sh "$G1_NIC" --family F3 --max-vx 0.5
```
上面分别是静站扭腰、摆臂、腰肩联合、前向行走叠加腰肩。可以使用 --sample 0..3 切换参考样本。默认准备4s、参考20s、归位3s；H2 使用 L2+↑、R1+A、L2+B。上肢入口的旋转、横移、后退限制为0；高速闭合曲线仍为仿真程序。

记录骨盆/腰反向补偿、实际肩部幅度、双脚相对朝向和位置漂移（足部量需相机或外部仪器）、站立与恢复、推进速度。日志含真实/参考关节、估计力矩、电机温度、IMU加速度与角速度和时间戳。

## 6. H3 全身跟踪 SuperMimic
```bash
cd ../tracking
python launch.py qualify
python launch.py preflight
python launch.py list
python launch.py sim --clip walk_01
```
真机从普通短动作开始，真实准备、停止、保护条件通过后再增加难度：
```bash
python launch.py real --network "$G1_NIC" --clip walk_01
```
遥控：LT+↑ 进入 FixStand；RT+A 进入跟踪；保持RT deadman；A播放、X停止、LT+B 进入Passive。参考结束会进入Passive阻尼，吊架承担重量。当前136条中125条高动态候选，覆盖61转向、59跳转/跨跳、5旋转/枢轴，另11常规。完整名字用 launch.py list，首批选择低风险常规动作，勿直接循环播放136条。记录参考完成比例、故障/保护原因、NWBO与骨盆航向误差、实际控制周期及入场/退场状态。

## 7. 单腿 DDC
```bash
cd ../single_support
bash sim2sim/run_ddc.sh --clip sample_left_5924_mj
bash sim2sim/run_ddc.sh --clip sample_right_8511_mj
bash sim2real/run_ddc.sh --clip sample_left_5924_mj --preflight
```
selected20.tsv 保留左右各10条候选。正式实验只需10条（左右各5条），A 组已按新版 Holosoma 稳定回站标准完成 10/10 实际 C++/DDS 回环；0.08 rad 固定姿态仅作诊断，保留原运行保护。报告绑定当前二进制与配置，A组真实入口 dry-run 已通过；B组仅备用，未取得新资格。实机运动仍待现场操作验收。此前视频的2976/4136/1929是展示案例，不在本包20动作白名单内。

DDC 操作流程：Passive → L2+↑ 启动 Holosoma 零速 RL 站立（上肢放松姿态需要时先自动受控准备，原策略入场检查不变） → 等待站稳并由现场人员确认保护吊架和支撑、调整吊绳 → 松开再按 R2+A 开始 DDC → 参考及回站尾段结束自动返回同一 Holosoma 零速站立。前后均禁止行走，不需按键完成回站；L2+B 阻尼停止。

## 8. 还需完成的实机程序
- 高速闭合曲线：需要实现安全的时间指令发生器、现场逐级验证、统一最大速度/转速及人工独立急停；现有实机禁止 twist-file，不能直接使用仿真入口。三组离线对照权重在 comparisons/；必须先完善目标机资格验证。
- 上肢+高速曲线：当前上肢实机入口禁转向，F3+曲线暂只能仿真。
- DDC：见第7节。 
- 纸面硬件实验数据目前都待采集；不得把仿真筛选数写为实机完成数。

## 9. 日志送回训练机
每个工况使用 experiments_log.csv 的独立行，填写实际policy、参考、指令、方向、试次、环境、终点误差、完成/保护原因、录像和日志路径。注意时间戳和仪器坐标。运行日志位于各任务 logs；至少保留原始CSV/NPZ、完整manifest/策略SHA、录像和仪器原始文件，避免后续无法复算。不要覆盖旧试次。外部相机仅用于评测；无外部位置时不能从命令积分推断真实位移。G1 无直接足底六轴力矩记录时，不宣称直接实测足底yaw moment。

## 10. 新窗口提示词
> 本目录是 NWBO-RL 交接部署包，请先读 HANDOFF_LAPTOP_ZH.md。在当前笔记本建立独立环境，编译并运行全任务离线 preflight、原生DDS回环，不连接或自动启动硬件。逐项报告结果并修复真实技术问题；保留现有安全门槛。根据上文实验清单，在我现场确认与保护条件满足后提供实际网卡和每项启动指令。尚未验收的DDC和闭合曲线先做本机仿真修复，不自行绕过保护。论文主稿暂不改，保留全部原始硬件数据。

详细接口查各子目录 README，当前版本以本包为准，不使用旧仓库中迁移前的 runbook。
