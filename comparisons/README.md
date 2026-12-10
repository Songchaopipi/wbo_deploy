# 离线对照策略
walking/BASE-H 与 Dynamic 为9500更新、seed43；upper_body/BASE-H 与 NWBO 为9500更新、seed42。用于仿真和下一阶段资格验证，不代表实机已验收。主部署入口仍使用 walking/policies/model_15999 与 upper_body/policy。Dynamic按训练定义将最后两维航向反馈置零，尚无独立训练端一致性帧。比较结果在 results/；源权重元数据是历史路径，运行须使用包内文件。

便携式闭合曲线仿真（不连接DDS）：
```bash
cd g1_deployment
python comparisons/replay_walking.py --jobs 4
python upper_body/closed_curve_upper.py --grid 1.2:1.2 1.5:1.2 --jobs 4
```
