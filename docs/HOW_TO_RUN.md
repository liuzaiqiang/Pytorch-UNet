# 命令（在项目根目录）
安装：bash sh/install_unet.sh；等待logs/install_unet*.exit_code为0并查看GPU_FORWARD_PASS。不同服务器可用 CONDA_BASE=/path/miniconda3 CONDA_ENV_PREFIX=/path/miniconda3/envs/unet bash sh/install_unet.sh。
数据预检：激活unet后 python -m medical.run check；可追加 --data-root /shared/data。
冒烟：CUDA_DEVICE=0 SMOKE_TEST=1 BATCH_SIZE=4 MAX_TRAIN_BATCHES=2 MAX_TEST_CASES=1 bash sh/start_train_synapse.sh
冒烟测试权重：CUDA_DEVICE=0 SMOKE_TEST=1 SAVE_PNG=0 CHECKPOINT=/absolute/SMOKE_epoch_001.pth bash sh/start_test_synapse.sh
合成测试：python -m unittest discover -s tests -p test_medical_synapse.py
待冒烟完整通过再正式训练：CUDA_DEVICE=0 IMG_SIZE=224 BATCH_SIZE=4 MAX_EPOCHS=150 BASE_LR=0.00001 SYNAPSE_TOPK_ENABLED=1 SYNAPSE_TOPK_SIZE=5 SYNAPSE_TOPK_DICE_THRESHOLD=75 SAVE_LAST=1 bash sh/run_seed_queue.sh synapse 2222 3407 5678
相同种子可排队三次。任务失败停止队列，独立任务日志及.exit_code位于logs/，训练config.json与权重同路径。检查进程前先看退出码和日志。
测试：CUDA_DEVICE=0 CHECKPOINT=/absolute/epoch_xxx.pth SAVE_PNG=1 bash sh/start_test_synapse.sh。自动恢复模型配置及名单Hash，测试文件在权重旁新目录。SAVE_PNG=0跳过全切片PNG，不影响指标和volume.npz；SAVE_PROBABILITY=1保存概率。TEST_TRACEBACK_SECONDS=120可定时打印栈，不会中止程序。
诊断离线配对：python research_diagnostics.py --baseline /baseline/research_diagnostics/per_case_organ.csv --current /current/research_diagnostics/per_case_organ.csv --out ./comparison_001
目前已完整接通 Synapse 和 ColonDB 两条医学分割入口。ColonDB 采用 EMCAD 论文参数，详见 [COLONDB.md](COLONDB.md)。其他医学数据集未适配。没有实现完整恢复优化器状态的断点训练，不提供虚假的resume命令。

