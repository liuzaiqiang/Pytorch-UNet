# U-Net论文及代码审计（2026-12-07）
论文：Ronneberger, Fischer, Brox, U-Net: Convolutional Networks for Biomedical Image Segmentation, MICCAI 2015, pp.234–241, DOI https://doi.org/10.1007/978-3-319-24574-4_28 。原作者Caffe工程 https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/ 。本仓库来源 https://github.com/milesial/Pytorch-UNet ，是Carvana PyTorch改写，不是原作者Synapse实现。
基线提交 21d7850f2af30a9695bbeea75f3136aa538cfc4a；EMCAD参考提交 95073da7dd511e2e1f874fa105f4c0e5ea741447（只读）。
|检查|2015论文/第三方代码|处理|
|---|---|---|
|编码解码|四级下采样/四级上采样，跳连拼接|保留第三方实现|
|卷积|原论文valid卷积及裁剪；第三方padding=1、BN、ReLU|不改回原论文|
|上采样|第三方默认转置卷积，另有bilinear|保留默认及选项|
|输出|第三方可指定通道|实例化1输入9输出，不改模型定义|
|训练|第三方RMSprop、CE+Dice、梯度裁剪；Carvana周期性验证调LR|保留优化器/损失/裁剪，医学模式固定LR，避免12病例控制训练|
|原始权重|Carvana分割权重，3输入/2输出|Synapse从头训练，无强制预训练|
|原始数据协议|2015论文与本仓库均不提供Synapse原作者18/12配置|按用户指定的统一EMCAD名单适配|
上游 train.py 的random_split、WandB、OOM自动尝试use_checkpointing是Carvana入口行为。其use_checkpointing将torch.utils.checkpoint当作可调用对象的潜在错误未改动；医学入口不调用该方法，也不自动缩小模型或修改batch。
P0：已实现患者交叉/重复/缺失检测和严格权重恢复；真实数据仍待验收。P1：无原作者Synapse专属超参，必须标注适配参数；共享测试集模型选择有偏。P2：新增共享路径、后台日志、种子队列和独立环境。P3：新增科研诊断与学习说明。未完成全面的原始论文逐项运行回归，不宣称P0全部清零。
