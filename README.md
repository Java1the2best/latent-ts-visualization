# 时序生成数据的潜空间可视分析软件

基于 LSTM-VAE 的时序数据潜空间可视化分析系统，涵盖数据导入、模型训练、潜空间降维可视化、异常检测与分析报告生成。

## 功能简介

系统支持 CSV、Excel 数据导入与自动校验清洗，基于 LSTM-VAE 进行时序潜空间编码与重构，提供 UMAP、t-SNE、PCA 三种降维方式下的二维、三维交互散点图，并实现基于重构误差与潜空间距离的异常检测、K-Means 聚类与模式簇分析，最后可生成 HTML 分析报告并导出 CSV 结果。

## 环境要求

Windows 10 或 11 的 64 位系统，Python 3.10（兼容 3.9 至 3.12），内存 8GB 及以上，硬盘 10GB 及以上（TensorFlow 及依赖体积较大）。网络仅在安装依赖时需要，运行时完全离线。

## 安装

双击项目根目录的 `install.bat`，按提示选择安装方式（推荐 venv），等待依赖安装完成即可，其中 TensorFlow 安装约需 10 至 30 分钟。也可手动执行：

    python -m venv backend\venv
    backend\venv\Scripts\activate
    pip install -r backend\requirements.txt

## 启动

双击项目根目录的 `run.bat`，脚本会自动检测 Python 环境与关键依赖、激活虚拟环境、选择可用端口（默认 5000，被占用时自动递增），随后启动服务并打开浏览器。也可手动启动：`python backend/app.py --port 8080`。

## 功能说明

数据管理：上传 CSV、Excel 文件并自动校验（时间列识别、缺失值填充、零方差列剔除、行数与数值范围检查），支持文件预览、统计与删除；内置 9 个 Time-MMD 领域信息，支持领域数据加载与多领域对比，并附带若干示例数据集（`backend/uploads/`）。

模型训练：LSTM-VAE 自动编码器，按数据规模自动选择标准版或轻量版结构；可调 epochs（5 至 200）、batch_size（8 至 256）、latent_dim（2 至 64）、timesteps（10 至 500），训练前自动校验数据与参数，并采用 KL 退火、早停、梯度裁剪等策略。

可视化分析：潜空间二维、三维散点图（ECharts 与 ECharts-GL），支持 UMAP、t-SNE、PCA 降维切换；基于重构误差与潜空间距离进行异常检测，提供 K-Means 聚类与模式簇分析，并展示训练、验证损失曲线。

分析与导出：生成含综合评级、核心指标、模式簇分析的 HTML 报告，并可导出含重构误差、异常标签、聚类标签、潜空间坐标的 CSV 结果。

## 项目结构

后端位于 `backend/`，其中 `app.py` 为 Flask 主程序，`utils/validators.py` 负责数据校验，`uploads/` 存放上传数据与示例数据，`models/` 存放训练生成的权重，另有 `test_integration.py`、`test_robustness.py` 两个测试文件。前端位于 `frontend/`，包含启动页、首页、数据管理、模型训练、可视化分析五个页面，静态依赖已本地化于 `static/lib/`。模型层位于 `model/`，其中 `train_vae.py` 为训练逻辑，`data_loader.py` 为数据加载与预处理。根目录另含 `run.bat`、`install.bat`、`run_tests.bat` 三个脚本及 `test_train.py` 冒烟测试。

## 常见问题

端口被占用：关闭占用程序后重试，`run.bat` 会自动尝试 5000 至 5010 的备用端口，可用 `netstat -ano | findstr :5000` 查看占用进程。

依赖缺失：运行 `install.bat` 重新安装，或执行 `pip install -r backend\requirements.txt`。

数据加载失败：确保 CSV 为 UTF-8 编码，数值列不含中文字符。

训练内存不足：减小 batch_size（如 16 至 32）或 latent_dim（如 2 至 8）。

中文乱码：`run.bat` 已设置 `chcp 65001`，如仍有乱码请检查 Windows 区域设置中的 Unicode UTF-8 选项。

浏览器未自动打开：手动访问 http://127.0.0.1:5000，实际端口以控制台输出为准。

## 后续完善计划

训练异步化：将模型训练迁移至独立进程或任务队列执行，主服务不再加载 TensorFlow，避免训练时内存占用过高影响服务稳定性，前端改为轮询训练状态。

结果可复现：统一固定随机种子，保证相同数据与参数下多次训练结果一致，便于实验对比。

数据划分规范化：先切分训练集、验证集与测试集，再在训练集上拟合标准化器，避免信息泄漏，并补充独立测试集用于评估泛化能力。

异常检测评测：在数据含 is_anomaly 等真值标签时接入真值，计算精确率、召回率与 F1 等指标，使评测结果可量化对比。

潜空间降维：结果中保存完整潜空间向量，使 UMAP、t-SNE、PCA 的切换真正作用于高维潜空间。

工程治理：将后端按功能拆分模块，训练过程改用日志替代 print 输出，增加并发训练锁，并补充真实数据测试与持续集成。

