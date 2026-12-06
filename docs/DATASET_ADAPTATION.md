# 数据协议
默认PROJECT_ROOT/../../../../data/Synapse，train_npz、test_vol_h5、lists/lists_Synapse/train.txt及test_vol.txt；支持DATA_ROOT、ROOT_PATH、VOLUME_PATH、LIST_DIR。只读不复制不写共享目录。程序校验18训练患者与12独立测试患者、重复样本、缺失/空文件、名单Hash；样本读取时校验image/label同形状、维度、有限值、整数0..8。真实名单以共享文件为准，不能在本环境验证具体患者身份。
标签0背景，1主动脉，2胆囊，3左肾，4右肾，5肝脏，6胰腺，7脾脏，8胃。训练对NPZ同步旋转翻转、图像三次插值、标签最近邻；沿用EMCAD已经预处理的CT数值，不执行Carvana的RGB/255处理。测试H5逐病例上下文管理读取，逐切片二维预测，最近邻恢复原尺寸后按三维评价；不构造假的医学空间元数据。volume.npz无损保存image/gt/pred；概率图是原网络网格并记录原始形状；EMCAD同一overlay函数、调色板、alpha .5、300 DPI，Figure总是关闭。
测试集在线监控用于复现用户指定协议，非独立验证；测试筛选有偏，论文不能报告为无偏测试。对比应使用预先固定epoch或独立外部验证；本版本不擅自另拆病例。
