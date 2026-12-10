# NWBO-DDC 24k 全库精选 10 条：笔记本增量部署包

策略：24,000 次环境迭代，actor ONNX SHA-256
`d6a709e62b2d9b18a1834a0f4219ee631c3f30bdf3a100064085a9c367208795`。
采用单次抬腿参考。全库 1,800 条参考筛选后，左/右各保留 5 条原生物理
回放中正式单腿动作合格的轨迹。此次合并包的 actor、NWBO ONNX、
10 条参考的全部数组及各自场景 SHA-256 与实际筛查的两组包一致。
合并包 10/10 C++ 离线预检通过。

**此包是部署候选，不是实机验收证明。** 没有执行真实机器人。
已测得末端 Holosoma 交接问题，完整生命周期验收没有通过；保留原有
硬件安全检查及验证门槛。原部署策略不覆盖。

将本 tar.gz 解压到已经存在 `g1_deployment` 目录的父目录：

```bash
tar -xzf ddc_24000_top10_laptop_update.tar.gz
cd g1_deployment/single_support
bash sim2sim/play_top10.sh --list
bash sim2sim/play_top10.sh 1
```

编号为 1–10；前 5 左腿支撑、后 5 右腿支撑。
在笔记本进入同一目录后，离线 Sim2Real 检查（不会发送电机命令）：

```bash
bash sim2real/run_ddc.sh \
  --policy-dir policies/swinglinks3_24000_all1800_selected10 \
  --clip sample_left_mirror_7232_mj --preflight
```
