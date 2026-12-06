# 验收报告 2026-12-07
实际环境：Python容器，torch 2.10.0+cpu、SciPy 1.17.0、h5py 3.15.1，无CUDA。GitHub网络无法从容器克隆；通过connector取源码后在本地还原，git hash-object 核对：
unet/unet_model.py caf79f47ffbed0033821a109376fecf9ff0bfc41
unet/unet_parts.py 986ba251f4b15aadd5261093074d2581f3d3f5b8
utils/dice_score.py c89eebee749969ef43a90c03506a3d38a19a70fd
medical/synapse.py 8630df57b4e2c1c65a547ca352204f5f1c9d45d7
PASS：上述原模型CPU输入[1,1,224,224]输出[1,9,224,224]，CE+Dice loss=3.1691014766693115，RMSprop反向更新输出层权重；严格保存、重载、eval输出torch.testing.assert_close通过。总注册参数31037001，实际state_dict文件124229723字节。
PASS：合成18 NPZ训练病例与12 H5测试病例，名单检查、训练resize/整数标签、H5读取通过；人为制造交叉病例时被拒绝。
NOT RUN：完整medical.run集成测试及仓库unittest套件、真实数据验证、真实CUDA前后向、完整PNG/诊断输出、TopN/队列集成、目标环境安装、真实耗时/显存。BLOCKED：无目标服务器、共享数据和CUDA。禁止将上述CPU测试理解成正式训练验收。
