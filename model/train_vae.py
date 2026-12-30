import numpy as np
import pandas as pd
import tensorflow as tf
import time
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
import sys
import os

# 修复 Windows 终端中文编码问题
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
    try:
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass
import warnings
warnings.filterwarnings('ignore')

# 添加模型路径
sys.path.append(os.path.dirname(__file__))
from data_loader import TimeMMDDataLoader

tf.get_logger().setLevel('ERROR')


def safe_normalize(arr):
    """安全归一化，处理全相同值的情况"""
    arr = np.asarray(arr, dtype=np.float64)
    arr_min = np.min(arr)
    arr_max = np.max(arr)
    rng = arr_max - arr_min
    if rng < 1e-12:
        return np.zeros_like(arr)
    return (arr - arr_min) / rng


def safe_divide(a, b, default=0.0):
    """安全除法"""
    if abs(b) < 1e-12:
        return default
    return a / b


class LSTM_VAE_Lite(tf.keras.Model):
    """Lightweight LSTM-VAE with Dense decoder. Decoder units are configurable."""

    def __init__(self, timesteps, n_features, latent_dim=2, lstm_units=6,
                 dropout_rate=0.12, l2_reg=0.0015, decoder_units=None):
        super(LSTM_VAE_Lite, self).__init__()
        self.timesteps = timesteps
        self.n_features = n_features
        self.latent_dim = latent_dim
        self.lstm_units = lstm_units

        if decoder_units is None:
            decoder_units = [32, 64]  # default, backward compat

        reg = tf.keras.regularizers.l2(l2_reg)

        # Encoder: single small LSTM
        self.encoder_lstm = tf.keras.layers.LSTM(
            lstm_units, return_sequences=False,
            kernel_regularizer=reg, recurrent_regularizer=reg,
            input_shape=(timesteps, n_features))
        self.encoder_bn = tf.keras.layers.BatchNormalization()
        self.encoder_dropout = tf.keras.layers.Dropout(dropout_rate)
        self.encoder_dense = tf.keras.layers.Dense(latent_dim * 2, kernel_regularizer=reg)

        # Decoder: configurable Dense layers
        self.decoder_dense1 = tf.keras.layers.Dense(decoder_units[0], activation='relu',
                                                    kernel_regularizer=reg,
                                                    input_shape=(latent_dim,))
        self.decoder_bn1 = tf.keras.layers.BatchNormalization()
        self.decoder_drop1 = tf.keras.layers.Dropout(dropout_rate * 0.8)
        self.decoder_dense2 = tf.keras.layers.Dense(decoder_units[1], activation='relu',
                                                    kernel_regularizer=reg)
        self.decoder_bn2 = tf.keras.layers.BatchNormalization()
        self.decoder_drop2 = tf.keras.layers.Dropout(dropout_rate * 0.8)
        self.decoder_output = tf.keras.layers.Dense(timesteps * n_features, kernel_regularizer=reg)
        self.decoder_reshape = tf.keras.layers.Reshape((timesteps, n_features))

    def encode(self, x):
        h = self.encoder_lstm(x)
        h = self.encoder_bn(h)
        h = self.encoder_dropout(h)
        z_params = self.encoder_dense(h)
        z_mean = z_params[:, :self.latent_dim]
        z_log_var = z_params[:, self.latent_dim:]
        return z_mean, z_log_var

    def reparameterize(self, mu, log_var):
        batch_size = tf.shape(mu)[0]
        eps = tf.random.normal(shape=(batch_size, self.latent_dim))
        return mu + eps * tf.exp(log_var * 0.5)

    def decode(self, z):
        h = self.decoder_dense1(z)
        h = self.decoder_bn1(h)
        h = self.decoder_drop1(h)
        h = self.decoder_dense2(h)
        h = self.decoder_bn2(h)
        h = self.decoder_drop2(h)
        h = self.decoder_output(h)
        return self.decoder_reshape(h)

    def call(self, x):
        z_mean, z_log_var = self.encode(x)
        z = self.reparameterize(z_mean, z_log_var)
        x_recon = self.decode(z)
        return x_recon, z_mean, z_log_var


class LSTM_VAE(tf.keras.Model):
    """增强版LSTM-VAE模型，支持Time-MMD多域数据，添加正则化防止过拟合"""

    def __init__(self, timesteps, n_features, latent_dim=8, lstm_units=None,
                 dropout_rate=0.3, l2_reg=0.001):
        super(LSTM_VAE, self).__init__()
        self.timesteps = timesteps
        self.n_features = n_features
        self.latent_dim = latent_dim

        if lstm_units is None:
            lstm_units = [64, 32]

        # 添加L2正则化
        l2_regularizer = tf.keras.regularizers.l2(l2_reg)

        # 编码器
        self.encoder_layers = []
        for i, units in enumerate(lstm_units):
            return_seq = (i < len(lstm_units) - 1)
            if i == 0:
                self.encoder_layers.append(
                    tf.keras.layers.LSTM(units, return_sequences=return_seq,
                                        kernel_regularizer=l2_regularizer,
                                        recurrent_regularizer=l2_regularizer,
                                        input_shape=(timesteps, n_features))
                )
            else:
                self.encoder_layers.append(
                    tf.keras.layers.LSTM(units, return_sequences=return_seq,
                                        kernel_regularizer=l2_regularizer,
                                        recurrent_regularizer=l2_regularizer)
                )
            self.encoder_layers.append(tf.keras.layers.Dropout(dropout_rate))

        self.encoder_output = tf.keras.layers.Dense(latent_dim * 2,
                                                   kernel_regularizer=l2_regularizer)

        # 解码器
        self.decoder_input = tf.keras.layers.RepeatVector(timesteps, input_shape=(latent_dim,))
        self.decoder_layers = []
        for units in reversed(lstm_units):
            self.decoder_layers.append(
                tf.keras.layers.LSTM(units, return_sequences=True,
                                    kernel_regularizer=l2_regularizer,
                                    recurrent_regularizer=l2_regularizer)
            )
            self.decoder_layers.append(tf.keras.layers.Dropout(dropout_rate))

        self.decoder_output = tf.keras.layers.TimeDistributed(
            tf.keras.layers.Dense(n_features)
        )

    def encode(self, x):
        """编码器前向传播"""
        for layer in self.encoder_layers:
            x = layer(x)
        z_mean_log_var = self.encoder_output(x)
        z_mean = z_mean_log_var[:, :self.latent_dim]
        z_log_var = z_mean_log_var[:, self.latent_dim:]
        return z_mean, z_log_var

    def reparameterize(self, mu, log_var):
        """重参数化技巧"""
        batch_size = tf.shape(mu)[0]
        eps = tf.random.normal(shape=(batch_size, self.latent_dim))
        return mu + eps * tf.exp(log_var * 0.5)

    def decode(self, z):
        """解码器前向传播"""
        x = self.decoder_input(z)
        for layer in self.decoder_layers:
            x = layer(x)
        x_recon = self.decoder_output(x)
        return x_recon

    def call(self, x):
        z_mean, z_log_var = self.encode(x)
        z = self.reparameterize(z_mean, z_log_var)
        x_recon = self.decode(z)
        return x_recon, z_mean, z_log_var


def vae_loss(x, x_recon, z_mean, z_log_var, kl_weight=0.2, feature_weights=None):
    """VAE损失函数"""
    if feature_weights is not None:
        squared_error = tf.square(x - x_recon)
        weighted_squared_error = squared_error * feature_weights
        recon_loss = tf.reduce_mean(weighted_squared_error)
    else:
        recon_loss = tf.reduce_mean(tf.keras.losses.mean_squared_error(x, x_recon))

    kl_loss = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
    total_loss = recon_loss + kl_weight * kl_loss
    return total_loss


def convert_to_python_type(obj, _depth=0):
    """将numpy类型转换为Python原生类型，防止递归深度过大"""
    if _depth > 20:
        return str(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, list):
        return [convert_to_python_type(i, _depth + 1) for i in obj]
    elif isinstance(obj, dict):
        return {str(k): convert_to_python_type(v, _depth + 1) for k, v in obj.items()}
    elif isinstance(obj, (np.bool_,)):
        return bool(obj)
    else:
        return obj


def train_lstm_vae(data_path, epochs=20, batch_size=32, latent_dim=8, timesteps=50):
    """
    训练LSTM-VAE模型（全动态适配，无硬编码列名）

    Args:
        data_path: 数据文件路径
        epochs: 训练轮数
        batch_size: 批次大小
        latent_dim: 潜空间维度（会自动根据特征数调整）
        timesteps: 时间窗口大小
    """
    print(f"Loading data: {data_path}")

    # 使用动态校验器加载数据 — 自动识别时间列、提取数值特征
    import sys, os as _os
    _backend_dir = _os.path.join(_os.path.dirname(__file__), '..', 'backend')
    sys.path.insert(0, _backend_dir)
    from utils.validators import load_and_validate_csv

    df, meta = load_and_validate_csv(data_path)
    feature_names = meta['feature_names']
    data = df[feature_names].values.astype(np.float32)

    n_samples = data.shape[0]
    n_features = data.shape[1]

    # 域检测（保持兼容性，用于日志和报告）
    data_loader = TimeMMDDataLoader()
    domain = data_loader._detect_domain(data_path, feature_names)
    info = {'feature_names': feature_names, 'domain': domain,
            'n_samples': n_samples, 'n_features': n_features,
            'time_col': meta.get('time_col')}

    print(f"Data loaded: {n_samples} samples, {n_features} features, domain={domain}")

    # ====== 自动调整 timesteps：小数据用短窗口，增加序列数以减轻过拟合 ======
    # 目标：至少 400 个序列，否则持续缩短窗口
    while n_samples - timesteps + 1 < 400 and timesteps > 10:
        timesteps = max(10, timesteps - 10)
    if n_samples <= timesteps:
        timesteps = max(10, n_samples // 2)
    print(f"Adaptive timesteps: {timesteps}")

    # 预处理数据
    sequences = data_loader.preprocess_for_vae(data, timesteps=timesteps)
    n_seq_samples = sequences.shape[0]

    if n_seq_samples < 2:
        raise ValueError(f"序列样本数太少 ({n_seq_samples})，请增加数据量或减小时间窗口")

    print(f"Sequences: {n_seq_samples} sequences, timesteps={timesteps}, features={n_features}")

    # ====== 分析数据特征 → 自动调整正则化强度 ======

    # 1. 计算特征自相关和噪声水平（越高 → 越容易过拟合 → 越需要正则化）
    seq_flat = sequences.reshape(-1, n_features)
    autocorrs = []
    noise_ratios = []
    for f in range(n_features):
        series = seq_flat[:, f]
        if len(series) > 1:
            ac = np.corrcoef(series[:-1], series[1:])[0, 1]
            ac = max(0, min(1, ac))  # clamp [-1,1] → [0,1]
            autocorrs.append(ac)
        diff_std = np.std(np.diff(series)) if len(series) > 2 else 0
        sig_std = np.std(series)
        noise_ratios.append(diff_std / (sig_std + 1e-8))
    mean_autocorr = float(np.mean(autocorrs)) if autocorrs else 0.0
    mean_noise = float(np.mean(noise_ratios)) if noise_ratios else 1.0

    # 2. "过拟合风险"打分：高自相关 + 低噪声 + 少样本 = 高风险
    #    过拟合风险 = autocorr / (noise_ratio * sqrt(n_sequences/1000))
    overfit_risk = mean_autocorr / (mean_noise * np.sqrt(n_seq_samples / 1000) + 1e-8)
    overfit_risk = np.clip(overfit_risk, 0.3, 5.0)

    print(f"Data analysis: autocorr={mean_autocorr:.3f}, noise_ratio={mean_noise:.3f}, overfit_risk={overfit_risk:.2f}")

    # 3. 根据过拟合风险动态配置
    latent_dim = min(latent_dim, max(2, n_features - 1))

    if overfit_risk > 2.5:
        # 极高风险：高自相关低噪声数据 → 轻量模型 + 强正则化
        use_lite_model = True
        lstm_units = [8]
        decoder_units = [16, 32]
        dropout_rate = 0.55
        l2_reg = 0.008
        kl_target = 0.25
        learning_rate = 0.0002
        patience = 30
        gradient_clip = 0.2
        noise_std = 0.10
        batch_size = max(batch_size, 64)
        latent_dim = min(latent_dim, 3)
    elif overfit_risk > 1.5:
        # 高风险：Energy 等
        use_lite_model = False
        lstm_units = [16]
        dropout_rate = 0.4
        l2_reg = 0.003
        kl_target = 0.2
        learning_rate = 0.0004
        patience = 12
        gradient_clip = 0.4
        noise_std = 0.05
        batch_size = max(batch_size, 48)
    elif overfit_risk > 0.8:
        # 中等风险：需要足够容量学习时序模式（特别对高噪声数据如 WebTraffic）
        use_lite_model = False
        lstm_units = [64]
        latent_dim = min(latent_dim, max(4, n_features - 1))
        dropout_rate = 0.3
        l2_reg = 0.001
        kl_target = 0.15
        learning_rate = 0.0005
        patience = 15
        gradient_clip = 0.5
        noise_std = 0.03
        batch_size = max(batch_size, 32)
    else:
        # 低风险：Finance 这类高噪声低自相关数据
        use_lite_model = False
        lstm_units = [64, 32]
        dropout_rate = 0.25
        l2_reg = 0.0005
        kl_target = 0.1
        learning_rate = 0.001
        patience = 5
        gradient_clip = 1.0
        noise_std = 0.0

    # KL 退火
    kl_warmup_epochs = max(8, epochs // 3) if overfit_risk > 1.5 else max(5, epochs // 4)

    print(f"Config: risk={overfit_risk:.2f} latent={latent_dim} lstm={lstm_units} lite={use_lite_model}")
    print(f"Regularization: dropout={dropout_rate} l2={l2_reg} kl={kl_target} noise={noise_std}")
    print(f"Training: lr={learning_rate} batch={batch_size} patience={patience} clip={gradient_clip}")

    # Shuffled split (avoid distribution shift from sequential split for trending time series)
    val_ratio = 0.25 if n_seq_samples < 1000 else 0.2
    indices = np.random.RandomState(42).permutation(n_seq_samples)
    split_idx = max(1, int((1 - val_ratio) * n_seq_samples))
    train_idx = indices[:split_idx]
    val_idx = indices[split_idx:]
    train_data_raw = sequences[train_idx]
    val_data = sequences[val_idx]
    val_split_note = 'shuffled'
    print(f"Train/Val ({val_split_note}): {len(train_data_raw)}/{len(val_data)} ratio={val_ratio}")

    # 创建模型 — 高风险数据用轻量版（Dense decoder），其余用标准版（LSTM decoder）
    if use_lite_model:
        model = LSTM_VAE_Lite(timesteps, n_features, latent_dim=latent_dim,
                              lstm_units=lstm_units[0] if isinstance(lstm_units, list) else lstm_units,
                              dropout_rate=dropout_rate,
                              l2_reg=l2_reg,
                              decoder_units=decoder_units)
    else:
        model = LSTM_VAE(timesteps, n_features, latent_dim=latent_dim,
                        lstm_units=lstm_units,
                        dropout_rate=dropout_rate,
                        l2_reg=l2_reg)

    # 优化器 - 学习率衰减
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=learning_rate,
        decay_steps=30,
        decay_rate=0.85
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)

    # 早停参数
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_weights = None

    # 训练循环
    start_time = time.time()
    loss_history = []
    val_loss_history = []
    recon_loss_history = []
    kl_loss_history = []

    print(f"Start training: epochs={epochs}, batch_size={batch_size}, latent_dim={latent_dim}")
    print(f"KL annealing: target={kl_target}, warmup={kl_warmup_epochs} epochs")

    def compute_loss_components(x_batch, z_mean, z_log_var, x_recon, kl_w):
        """分解总损失为重构项和KL正则项"""
        recon = tf.reduce_mean(tf.keras.losses.mean_squared_error(x_batch, x_recon))
        kl = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
        total = recon + kl_w * kl + tf.add_n(model.losses)
        return total, recon, kl

    @tf.function
    def train_step(x_batch, kl_w):
        with tf.GradientTape() as tape:
            x_recon, z_mean, z_log_var = model(x_batch, training=True)
            vae_loss_value = vae_loss(x_batch, x_recon, z_mean, z_log_var, kl_weight=kl_w)
            total_loss = vae_loss_value + sum(model.losses)
        gradients = tape.gradient(total_loss, model.trainable_variables)
        gradients = [tf.clip_by_value(g, -gradient_clip, gradient_clip) for g in gradients]
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        # 同步计算损失分量（注：含L2正则项，分量之和可能不完全等于total_loss）
        recon = tf.reduce_mean(tf.keras.losses.mean_squared_error(x_batch, x_recon))
        kl = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
        return total_loss, recon, kl

    @tf.function
    def val_step(x_batch, kl_w):
        x_recon, z_mean, z_log_var = model(x_batch, training=False)
        vae_loss_value = vae_loss(x_batch, x_recon, z_mean, z_log_var, kl_weight=kl_w)
        total_loss = vae_loss_value + sum(model.losses)
        recon = tf.reduce_mean(tf.keras.losses.mean_squared_error(x_batch, x_recon))
        kl = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
        return total_loss, recon, kl

    for epoch in range(epochs):
        # KL退火：线性增长
        if epoch < kl_warmup_epochs:
            kl_w = kl_target * (epoch + 1) / kl_warmup_epochs
        else:
            kl_w = kl_target

        # 训练 — 加高斯噪声防止死记硬背（数据增强）
        idx = np.random.permutation(len(train_data_raw))
        train_shuffled = train_data_raw[idx].copy()
        if noise_std > 0:
            train_shuffled += np.random.normal(0, noise_std, train_shuffled.shape).astype(np.float32)
        epoch_loss = 0.0
        epoch_recon = 0.0
        epoch_kl = 0.0
        batch_count = 0

        for i in range(0, len(train_shuffled), batch_size):
            batch = train_shuffled[i:i+batch_size]
            batch_loss, batch_recon, batch_kl = train_step(batch, kl_w)
            epoch_loss += float(batch_loss)
            epoch_recon += float(batch_recon)
            epoch_kl += float(batch_kl)
            batch_count += 1

        train_loss = epoch_loss / max(batch_count, 1)
        train_recon = epoch_recon / max(batch_count, 1)
        train_kl = epoch_kl / max(batch_count, 1)

        # 验证
        if len(val_data) > 0:
            val_loss = 0.0
            val_count = 0
            for i in range(0, len(val_data), batch_size):
                batch = val_data[i:i+batch_size]
                batch_loss, _, _ = val_step(batch, kl_w)
                val_loss += float(batch_loss)
                val_count += 1
            val_loss = val_loss / max(val_count, 1)
        else:
            val_loss = train_loss

        loss_history.append(round(train_loss, 6))
        val_loss_history.append(round(val_loss, 6))
        recon_loss_history.append(round(train_recon, 6))
        kl_loss_history.append(round(train_kl, 6))

        # 早停检查
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_weights = model.get_weights()
            marker = " *"
        else:
            patience_counter += 1
            marker = ""

        # 打印日志
        gap = val_loss - train_loss
        if gap < 0.1:
            status = "GOOD"
        elif gap < 0.3:
            status = "WARN"
        else:
            status = "OVERFIT"
        print(f"Epoch {epoch+1:3d}/{epochs} | KL={kl_w:.3f} | Train: {train_loss:.4f}  Val: {val_loss:.4f}  Gap: {gap:.3f} [{status}]{marker}")

        # 检查早停
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered at epoch {epoch+1}")
            print(f"Best validation loss: {best_val_loss:.4f}")
            if best_model_weights is not None:
                model.set_weights(best_model_weights)
            break

    train_time = round(time.time() - start_time, 2)
    actual_epochs = epoch + 1
    print(f"\nTraining completed in {train_time}s, {actual_epochs} epochs")
    print(f"Final - Train Loss: {loss_history[-1]:.4f}, Val Loss: {val_loss_history[-1]:.4f}")

    # ---------- 预测与分析 ----------
    x_recon, z_mean, z_log_var = model(sequences, training=False)
    x_recon_np = x_recon.numpy()
    z_mean_np = z_mean.numpy()

    # 计算重构误差
    recon_errors = np.mean(np.square(sequences - x_recon_np), axis=(1, 2))
    recon_error_mean = round(float(np.mean(recon_errors)), 4)
    recon_error_std = round(float(np.std(recon_errors)), 4)

    # ---------- 聚类分析（自适应聚类数）----------
    n_clusters = min(3, n_seq_samples - 1)
    n_clusters = max(n_clusters, 1)

    cluster_labels = np.zeros(n_seq_samples, dtype=int)
    cluster_centers = None
    latent_distance_mean = 0.0
    latent_distances_min = np.zeros(n_seq_samples)

    if n_clusters >= 2 and n_seq_samples >= 3:
        try:
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(z_mean_np)
            cluster_centers = kmeans.cluster_centers_

            # 计算到聚类中心的距离
            latent_distances = cdist(z_mean_np, cluster_centers, 'euclidean')
            latent_distances_min = np.min(latent_distances, axis=1)
            latent_distance_mean = round(float(np.mean(latent_distances_min)), 4)
        except Exception as e:
            print(f"聚类失败 (非致命): {e}, 使用默认标签")
    else:
        print(f"样本数不足以聚类 (n_seq={n_seq_samples})，跳过聚类分析")

    # ---------- 异常分数计算 ----------
    recon_error_norm = safe_normalize(recon_errors)
    latent_dist_norm = safe_normalize(latent_distances_min)

    anomaly_score = 0.6 * recon_error_norm + 0.4 * latent_dist_norm

    # 安全计算分位数
    if len(anomaly_score) > 0:
        anomaly_threshold = round(float(np.percentile(anomaly_score, 90)), 4)
    else:
        anomaly_threshold = 0.5

    anomaly_labels = (anomaly_score > anomaly_threshold).astype(int)
    anomaly_count = int(np.sum(anomaly_labels))
    anomaly_ratio = round(safe_divide(anomaly_count, len(anomaly_labels), 0.0) * 100, 2)

    # ---------- 聚类评估指标 ----------
    silhouette = -1.0
    calinski = 0.0
    davies = 1.0

    unique_labels = np.unique(cluster_labels)
    if len(unique_labels) > 1 and len(cluster_labels) > len(unique_labels):
        try:
            silhouette = round(float(silhouette_score(z_mean_np, cluster_labels)), 4)
        except Exception as e:
            print(f"轮廓系数计算失败: {e}")
        try:
            calinski = round(float(calinski_harabasz_score(z_mean_np, cluster_labels)), 4)
        except Exception as e:
            print(f"Calinski-Harabasz 指数计算失败: {e}")
        try:
            davies = round(float(davies_bouldin_score(z_mean_np, cluster_labels)), 4)
        except Exception as e:
            print(f"Davies-Bouldin 指数计算失败: {e}")

    # ---------- 聚类特征分析（自动命名）----------
    cluster_names = {}
    cluster_profiles = {}
    feature_names = info.get('feature_names', [f'f{i}' for i in range(n_features)])
    if cluster_centers is not None and n_clusters >= 2:
        # 将聚类中心解码回原始特征空间，分析每簇的"原型"特征
        for c in range(n_clusters):
            mask = cluster_labels == c
            if np.sum(mask) < 3:
                cluster_names[str(c)] = f'簇 {c}'
                continue
            # 取该簇的重构样本，计算平均特征值
            cluster_recon = x_recon_np[mask]
            cluster_mean = np.mean(cluster_recon, axis=(0, 1))  # [n_features]
            global_mean = np.mean(x_recon_np, axis=(0, 1))
            # 找出最高和最低的特征
            deviations = cluster_mean - global_mean
            top_idx = int(np.argmax(deviations))
            bot_idx = int(np.argmin(deviations))
            top_name = feature_names[top_idx] if top_idx < len(feature_names) else f'f{top_idx}'
            bot_name = feature_names[bot_idx] if bot_idx < len(feature_names) else f'f{bot_idx}'
            if deviations[top_idx] > 0.5 * np.std(cluster_mean):
                high_label = f'高{top_name}'
            else:
                high_label = f'{top_name}偏高'
            if deviations[bot_idx] < -0.5 * np.std(cluster_mean):
                low_label = f'低{bot_name}'
            else:
                low_label = f'{bot_name}偏低'
            cluster_names[str(c)] = f'{high_label}-{low_label} 簇'
            cluster_profiles[str(c)] = {
                'size': int(np.sum(mask)),
                'ratio': round(float(np.sum(mask)) / n_seq_samples * 100, 1),
                'anomaly_ratio': round(float(np.sum(anomaly_labels[mask])) / max(np.sum(mask), 1) * 100, 1),
                'top_feature': top_name,
                'bottom_feature': bot_name
            }
        print(f"Cluster names: {cluster_names}")
    else:
        cluster_names = {str(c): f'簇 {c}' for c in unique_labels}

    # ---------- 降维可视化 ----------
    # 2D降维
    if latent_dim >= 2:
        z_2d = z_mean_np[:, :2]
    else:
        z_2d = np.column_stack([z_mean_np[:, 0], np.zeros(len(z_mean_np))])

    # 3D降维
    if latent_dim >= 3:
        z_3d = z_mean_np[:, :3]
    elif latent_dim == 2:
        z_3d = np.column_stack([z_mean_np, np.zeros((len(z_mean_np), 1))])
    else:
        z_3d = np.column_stack([z_mean_np, np.zeros((len(z_mean_np), 2))])

    # ---------- 特征重要性 ----------
    feature_errors = np.mean(np.square(sequences - x_recon_np), axis=(0, 1))
    feature_importance = {
        f'feature_{i}': round(float(err), 4)
        for i, err in enumerate(feature_errors)
    }

    # ---------- 保存模型权重 ----------
    import os as _os, hashlib
    _model_dir = _os.path.join(_os.path.dirname(__file__), '..', 'backend', 'models')
    _os.makedirs(_model_dir, exist_ok=True)
    # MD5 哈希作为唯一标识，实现模型与文件解耦
    _file_hash = hashlib.md5(data_path.encode('utf-8')).hexdigest()[:12]
    _weight_path = _os.path.join(_model_dir, f'{_file_hash}.weights.h5')
    try:
        model.save_weights(_weight_path)
        print(f"Model weights saved to: {_weight_path} (id: {_file_hash})")
    except Exception as e:
        print(f"Warning: failed to save weights: {e}")
        _file_hash = None

    # 存储前20个样本的真实原始vs重构（仅第一特征，用于前端对比图表）
    n_recon_samples = min(20, n_seq_samples)
    recon_samples = {
        'original': sequences[:n_recon_samples, :, 0].tolist(),
        'reconstructed': x_recon_np[:n_recon_samples, :, 0].tolist()
    }

    # ---------- 结果整合 ----------
    result = {
        'train_time': train_time,
        'epochs': actual_epochs,
        'latent_dim': latent_dim,
        'timesteps': timesteps,
        'n_samples': n_samples,
        'n_features': n_features,
        'n_sequences': n_seq_samples,
        'domain': info.get('domain', 'Unknown'),
        'loss_history': loss_history,
        'val_loss_history': val_loss_history,
        'recon_loss_history': recon_loss_history,
        'kl_loss_history': kl_loss_history,
        'recon_error_mean': recon_error_mean,
        'recon_error_std': recon_error_std,
        'recon_error_list': recon_errors.tolist(),
        'anomaly_score_list': anomaly_score.tolist(),
        'anomaly_threshold': anomaly_threshold,
        'anomaly_count': anomaly_count,
        'anomaly_ratio': anomaly_ratio,
        'silhouette_score': silhouette,
        'calinski_score': calinski,
        'davies_bouldin_score': davies,
        'latent_distance_mean': latent_distance_mean,
        'cluster_labels': cluster_labels.tolist(),
        'cluster_names': cluster_names,
        'cluster_profiles': cluster_profiles,
        'z_2d': z_2d.tolist(),
        'z_3d': z_3d.tolist(),
        'feature_importance': feature_importance,
        'data_info': info,
        'early_stopped': (patience_counter >= patience),
        'recon_samples': recon_samples,
        'model_id': _file_hash
    }

    result = convert_to_python_type(result)
    print(f"Result: anomalies={anomaly_count}({anomaly_ratio}%), "
          f"silhouette={silhouette}, latent_dist_mean={latent_distance_mean}")
    return result


if __name__ == '__main__':
    import sys as _sys, os as _os
    # 测试入口：python train_vae.py <path_to_csv>
    if len(_sys.argv) > 1:
        test_path = _sys.argv[1]
    else:
        # Fallback: 生成模拟数据测试
        import tempfile
        data_loader = TimeMMDDataLoader()
        test_data = data_loader._generate_realistic_domain_data('WebTraffic', n_samples=1000)
        with tempfile.NamedTemporaryFile(suffix='.csv', delete=False) as f:
            test_data.to_csv(f.name, index=False)
            test_path = f.name

    result = train_lstm_vae(test_path, epochs=5, batch_size=16)
    print("Test completed!")
    print(f"Training time: {result['train_time']}s")
    print(f"Features: {result['n_features']}, Anomalies: {result['anomaly_count']}")
    print(f"Model ID: {result.get('model_id', 'N/A')}")
