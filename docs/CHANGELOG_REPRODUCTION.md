# 2026-12-07 修改记录
新增medical/synapse.py：18/12名单预检、读文件自动关闭、配对增强；medical/run.py：独立医学入口、每轮Dice、TopN、last、严格重载、完整评价和输出；research_diagnostics.py：直接复用EMCAD诊断实现；sh/：独立环境、后台PID/退出码、串行队列；requirements_medical.txt：独立医学依赖；tests/：合成测试；docs/：审计说明。
原有unet/、train.py、predict.py、evaluate.py、utils/保持原字节，不修改Carvana行为。网络结构差异只来自实例化的1输入9输出。没有启动任何长训练或删除历史实验。TopN仅删除当前新运行中被挤出榜单的候选权重，不会删除既有历史目录。默认同分保留早轮。
未完成：真实GPU/数据验收、全部逐行200字注释、5000字模型手册、其他数据集适配、断点完整恢复和统一论文拼图工具。已提供无损预测与配对CSV作为离线工具输入。
