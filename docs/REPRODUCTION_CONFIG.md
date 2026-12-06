# 实验配置
|项目|milesial Carvana默认|本Synapse适配默认|
|---|---|---|
|输入|RGB，scale=.5|单通道224×224|
|类别|2|9|
|batch|1|4（待GPU实测）|
|epochs|5|150（适配预算）|
|LR|1e-5|1e-5|
|优化器|RMSprop|RMSprop|
|weight decay|1e-8|1e-8|
|momentum|0.999|0.999|
|clip norm|1.0|1.0|
|损失|CE+soft Dice|同一函数、包括背景|
|调度器|ReduceLROnPlateau(max)|常数LR；不允许共享测试分数控制更新|
|bilinear|False|False|
|AMP|False|False|
|预训练|可选Carvana|无|
|TopN|无|5、Dice≥75%，同分早轮优先|
|最后权重|每轮保存|SAVE_LAST=1，完整评价后保存last_epoch|
本适配参数不是原论文Synapse报告。随机种子默认2222，训练每轮完整遍历18病例切片，12例每轮只计算Dice。进入TopN或需要last才进行完整指标。统一空类策略来自EMCAD：预测非空GT空=1/0/1/0，其余空组合=0/0/0/0（Dice/HD95/IoU/ASSD）；独立诊断另有unified Dice和空类标志，不能混用。距离单位为网格体素，非mm。默认Python3.10、torch2.1.2+cu118、torchvision0.16.2，见requirements_medical.txt；未在目标服务器安装验收。
