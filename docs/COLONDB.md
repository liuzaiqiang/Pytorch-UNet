# ColonDB / CVC-ColonDB
保留 unet/ 的原始网络实现，RGB 三通道、单输出 logit，从头训练。
U-Net 2015 原论文没有 ColonDB 实验；训练核心设置参照 EMCAD CVPR 2024 §4.1，目标是独立的 U-Net 论文可视化对照而非复刻 EMCAD，也不是原始 U-Net 超参数。
https://openaccess.thecvf.com/content/CVPR2024/papers/Rahman_EMCAD_Efficient_Multi-scale_Convolutional_Attention_Decoding_for_Medical_Image_Segmentation_CVPR_2024_paper.pdf
默认 AdamW、352×352、batch 4（适应显存，论文为16，可显式覆盖）、200 epoch、lr/weight decay 1e-4、0.75/1/1.25（按32倍数取整）、梯度值裁剪0.5、weighted BCE + weighted IoU，统一主要优化条件而不修改网络。只对 U-Net 单输出算损失，不添加 EMCAD 多头。常数学习率为适配选择；可切换 cosine。当前 EMCAD 公开代码使用 batch 8、lr 5e-4 和 cosine，与论文不一致。
RGB ImageNet 归一化、旋转和翻转；验证/测试不做随机增强。原尺寸 GT，双线性恢复 logits、sigmoid 后单图 min-max 归一化，再按0.5二值化；逐图 Dice/IoU 求均值。GT 原图二值化，不做缩放往返。参考用户 EMCAD 261129_DySampledtscy_PointRendkndxh 的灰度 mask 最大值超过10时以128阈值，否则非零；彩色 mask 取 RGB 最大通道并以128阈值。PIL 的输入缩放和增强实现与 EMCAD OpenCV/Albumentations 不完全相同。Dice/IoU 按参考分支无平滑计数公式、双空为1；报告宏平均与标准差。
## 路径
项目上四级 data/polyp/target/{CVC-ColonDB 或 ColonDB}/{train,val,test}/{images,masks}。必须有三份已有划分，按大小写无关的文件 stem 严格匹配，拒绝跨划分同名和相同图像内容；记录和参考 EMCAD 同格式的 filename manifest SHA-256（不是像素文件内容哈希）；不会改变或自动重划分共享数据。DATA_ROOT 可指定 data 或 polyp/target，DATASET_ROOT 可直接指定数据集根，TRAIN_PATH/VAL_PATH/TEST_PATH 可独立指定。
## 启动
在根目录执行，后台运行，日志/PID/exit_code 均在 logs/。Conda 路径根据服务器实际替换。队列按顺序训练，失败立即停止。
```bash
CONDA_BASE=/root/miniconda3 CONDA_ENV_PREFIX=/root/miniconda3/envs/unet CUDA_DEVICE=0 IMG_SIZE=352 BATCH_SIZE=4 MAX_EPOCHS=200 BASE_LR=0.0001 WEIGHT_DECAY=0.0001 GRADIENT_CLIPPING=0.5 NUM_WORKERS=0 USE_AMP=1 MULTISCALE=1 AUGMENTATION=1 SCHEDULER=constant TOP_N_ENABLED=0 SAVE_LAST=0 bash sh/run_seed_queue.sh colondb 2222 3407 5678
CONDA_BASE=/root/miniconda3 CONDA_ENV_PREFIX=/root/miniconda3/envs/unet CUDA_DEVICE=0 CHECKPOINT=/absolute/path/best.pth TEST_BATCH_SIZE=1 THRESHOLD=0.5 SAVE_PNG=1 SAVE_REFERENCE=1 SAVE_PROBABILITY=0 bash sh/start_test_colondb.sh
```
同一个测试脚本加 EVAL_SPLIT=val 可单独验证。训练每轮在 val 上评估，best.pth 不受 TopN 阈值影响，TopN 由验证 Dice 百分数门槛筛选；测试集不参与模型选择。测试优先从权重旁 config.json 恢复数据及模型配置；如无 config.json，使用指定 DATASET_ROOT、IMG_SIZE 和 BILINEAR（默认352、0）。
测试输出 predictions/<原图stem>.png、images/、ground_truth/（SAVE_REFERENCE=1）、test_metrics.csv、metrics.json；单图概率图可选以 PNG 保存（不是校准概率）。同一权重重复测试使用独立目录，不做人为后处理。测试时必须使用训练保存的 IMG_SIZE/BILINEAR 和相同数据清单。不要按测试集挑选模型权重或为每个模型调阈值。
24GB GPU 对原版 U-Net 的多尺度 batch 16 可能不足；先 BATCH_SIZE=2 USE_AMP=1 SMOKE_TEST=1 启动单种子冒烟，再实测增大批量。冒烟权重与正式训练隔离，测试时必须 SMOKE_TEST=1。
## 核验
已通过 Python 编译、Shell 语法、四项合成数据配对/掩膜阈值/指标/清单哈希/重复划分单元测试，以及模拟 Conda/Python 的双种子串行队列和退出码核验。当前执行环境无 PyTorch/CUDA，未跑真实网络和数据。
