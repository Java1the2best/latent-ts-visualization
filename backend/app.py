import os
import json
import logging
import atexit
import gc
import numpy as np
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
try:
    import umap
    HAS_UMAP = True
except ImportError:
    HAS_UMAP = False

import pandas as pd
from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
from werkzeug.utils import secure_filename
import sys
import time
import threading
import urllib.request
import webbrowser

# 修复 Windows 终端中文编码问题
if sys.platform == 'win32':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

# 添加模型路径
sys.path.append(os.path.join(os.path.dirname(__file__), '../model'))
from data_loader import TimeMMDDataLoader
from validators import validate_csv_schema, ValidationError

# TensorFlow 懒加载 — 不在启动时导入，只在用户点击"训练"时才加载
_train_lstm_vae = None
_tf_loaded = False

def _get_train_fn():
    """懒加载 LSTM-VAE 训练函数，首次调用时导入 TensorFlow"""
    global _train_lstm_vae, _tf_loaded
    if _train_lstm_vae is None:
        # 屏蔽 TensorFlow 噪声日志
        os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
        os.environ.setdefault('TF_ENABLE_ONEDNN_OPTS', '0')
        # 限制线程数，降低 TensorFlow 峰值内存占用（本项目数据量小，足够）
        os.environ.setdefault('TF_NUM_INTRAOP_THREADS', '2')
        os.environ.setdefault('TF_NUM_INTEROP_THREADS', '2')
        import tensorflow as tf
        tf.get_logger().setLevel('ERROR')
        try:
            tf.config.threading.set_intra_op_parallelism_threads(2)
            tf.config.threading.set_inter_op_parallelism_threads(2)
        except Exception:
            pass
        # GPU 显存按需分配
        try:
            gpus = tf.config.experimental.list_physical_devices('GPU')
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            if gpus:
                logger.info(f'检测到 {len(gpus)} GPU，已启用按需显存分配')
        except Exception:
            pass
        from train_vae import train_lstm_vae
        _train_lstm_vae = train_lstm_vae
        _tf_loaded = True
        logger.info('TensorFlow 已加载（首次训练触发）')
    return _train_lstm_vae

# ==== 项目根目录和日志目录 ====
BASE_DIR = os.path.dirname(__file__)
PROJECT_ROOT = os.path.abspath(os.path.join(BASE_DIR, '..'))
LOGS_DIR = os.path.join(PROJECT_ROOT, 'logs')
os.makedirs(LOGS_DIR, exist_ok=True)

# 日志配置 - 使用 logs/ 目录
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(os.path.join(LOGS_DIR, 'app.log'), encoding='utf-8'),
        logging.FileHandler(os.path.join(BASE_DIR, 'server.log'), encoding='utf-8')  # 保留旧日志位置
    ]
)
logger = logging.getLogger(__name__)

# ==== 离线模式检测 ====
def check_network():
    """检测网络连接状态"""
    try:
        urllib.request.urlopen('https://www.baidu.com', timeout=2)
        return True
    except Exception:
        return False

IS_ONLINE = check_network()
if not IS_ONLINE:
    logger.warning('网络不可用，已切换至离线模式')
    logger.info('Running in offline mode')
else:
    logger.info('网络连接正常，运行在在线模式')

# 初始化 Flask 应用
app = Flask(__name__,
            static_folder='../frontend/static',
            template_folder='../frontend')
CORS(app)

# 配置
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
TEMP_FOLDER = os.path.join(BASE_DIR, 'temp')
DATA_FOLDER = os.path.join(BASE_DIR, 'data')
TIMEMMD_DATASET_PATH = os.environ.get('TIMEMMD_PATH', os.path.join(BASE_DIR, 'data'))
ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls'}
MAX_FILE_SIZE = 500 * 1024 * 1024  # 500MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['TEMP_FOLDER'] = TEMP_FOLDER
app.config['DATA_FOLDER'] = DATA_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# 创建文件夹
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(TEMP_FOLDER, exist_ok=True)
os.makedirs(DATA_FOLDER, exist_ok=True)

# 初始化数据加载器 (传入本地数据集路径)
_data_loader_lock = threading.Lock()
data_loader = TimeMMDDataLoader(DATA_FOLDER, timemmd_path=TIMEMMD_DATASET_PATH)

# 本地 Time-MMD 数据集领域映射
TIMEMMD_DOMAINS = {
    'Agriculture': ['agriculture', 'crop', 'farm'],
    'Climate': ['climate', 'weather', 'temperature'],
    'Energy': ['energy', 'power', 'electricity'],
    'Finance': ['finance', 'stock', 'market'],
    'Health': ['health', 'medical', 'disease'],
    'Traffic': ['traffic', 'transport', 'vehicle'],
    'Economic': ['economic', 'gdp', 'inflation'],
    'Retail': ['retail', 'sales', 'commerce'],
    'WebTraffic': ['web', 'internet', 'online']
}

# 训练参数合法范围
PARAM_RANGES = {
    'epochs': (5, 200),
    'batch_size': (8, 256),
    'latent_dim': (2, 64),
    'timesteps': (10, 500)
}

# -------------------------- 辅助函数 --------------------------

def get_json(default=None):
    """安全获取 request.json，避免 NoneType 崩溃"""
    if default is None:
        default = {}
    if request.is_json and request.json is not None:
        return request.json
    logger.warning("Request is not JSON or body is empty")
    return default


def allowed_file(filename):
    """检查文件格式"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def safe_path_join(base_dir, filename):
    """安全拼接路径，防止路径穿越攻击"""
    safe_name = secure_filename(filename)
    if not safe_name:
        raise ValueError("非法的文件名")
    full_path = os.path.normpath(os.path.join(base_dir, safe_name))
    # 确保结果路径在 base_dir 之内
    if not full_path.startswith(os.path.normpath(base_dir)):
        raise ValueError("路径穿越攻击被拦截")
    return full_path


def get_domain_info(domain_key):
    """获取领域信息"""
    domains = data_loader.DOMAINS
    if domain_key in domains:
        return {
            'key': domain_key,
            **domains[domain_key]
        }
    return None


def validate_train_params(params):
    """校验训练参数，返回 (cleaned_params, error_msg)"""
    cleaned = {}
    for key, (lo, hi) in PARAM_RANGES.items():
        try:
            val = int(params.get(key, lo))
        except (TypeError, ValueError):
            return None, f"参数 '{key}' 必须是整数"
        if val < lo or val > hi:
            return None, f"参数 '{key}' 超出范围 [{lo}, {hi}]，当前值: {val}"
        cleaned[key] = val
    return cleaned, None


# -------------------------- 路由 --------------------------

@app.route('/')
def index():
    """首页"""
    files = [f for f in os.listdir(UPLOAD_FOLDER) if allowed_file(f)]
    return render_template('index.html', data_count=len(files))


@app.route('/splash')
def splash():
    """启动加载页 — 展示进度动画，后端就绪后自动跳转首页"""
    return render_template('splash.html')


@app.route('/data-manage')
def data_manage():
    """数据管理页"""
    files = [f for f in os.listdir(UPLOAD_FOLDER) if allowed_file(f)]
    return render_template('data_manage.html', files=files)


@app.route('/model-train')
def model_train():
    """模型训练页"""
    files = [f for f in os.listdir(UPLOAD_FOLDER) if allowed_file(f)]
    return render_template('model_train.html', files=files)


@app.route('/visualization')
def visualization():
    """可视化分析页"""
    return render_template('visualization.html')


# -------------------------- API 接口 --------------------------

@app.route('/api/health', methods=['GET'])
def health_check():
    """系统健康检查"""
    try:
        files = [f for f in os.listdir(UPLOAD_FOLDER) if allowed_file(f)]
        result_path = os.path.join(app.config['TEMP_FOLDER'], 'train_result.json')
        has_model = os.path.exists(result_path)

        return jsonify({
            'code': 200,
            'status': 'running',
            'offline_mode': not IS_ONLINE,
            'data': {
                'uploaded_files': len(files),
                'available_domains': len(data_loader.get_available_domains()),
                'local_domains': len(data_loader.local_domains),
                'has_trained_model': has_model,
                'online': IS_ONLINE,
                'tf_loaded': _tf_loaded,
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
            }
        })
    except Exception as e:
        logger.error(f"健康检查失败: {e}")
        return jsonify({'code': 500, 'status': 'error', 'msg': str(e), 'offline_mode': not IS_ONLINE})


@app.route('/api/domains', methods=['GET'])
def get_domains():
    """获取所有可用的 Time-MMD 领域"""
    try:
        with _data_loader_lock:
            domains = data_loader.get_available_domains()
        return jsonify({
            'code': 200,
            'data': domains
        })
    except Exception as e:
        logger.error(f"获取领域列表失败: {e}")
        return jsonify({'code': 500, 'msg': f'获取领域列表失败: {str(e)}'})


@app.route('/api/network-status', methods=['GET'])
def network_status():
    """获取网络状态"""
    global IS_ONLINE
    IS_ONLINE = check_network()
    return jsonify({
        'code': 200,
        'data': {
            'online': IS_ONLINE,
            'offline_mode': not IS_ONLINE
        },
        'msg': '网络正常' if IS_ONLINE else '已切换至离线模式，在线功能不可用，但本地功能正常'
    })


@app.route('/api/download-domain', methods=['POST'])
def download_domain():
    """加载指定领域的 Time-MMD 数据（仅限本地已有数据集）"""
    try:
        body = get_json()
        if not body:
            return jsonify({'code': 400, 'msg': '请求体不能为空，请发送 JSON 数据'})

        domain = body.get('domain')
        if not domain:
            return jsonify({'code': 400, 'msg': '请指定数据领域（domain 参数不能为空）'})

        if not isinstance(domain, str) or domain not in data_loader.DOMAINS:
            return jsonify({'code': 400, 'msg': f'未知领域: {domain}'})

        # 加载数据，加锁保护
        with _data_loader_lock:
            try:
                filepath = data_loader.download_domain_data(domain, force_download=False)
            except ValueError as e:
                return jsonify({'code': 400, 'msg': str(e)})

        filename = os.path.basename(filepath)

        # 复制到上传文件夹
        import shutil
        dest_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        shutil.copy2(filepath, dest_path)

        # 检查是否来自本地数据集
        with _data_loader_lock:
            is_local = domain in data_loader.local_domains

        source_type = "本地数据集" if is_local else "模拟数据"

        logger.info(f"领域 {domain} 数据加载成功 (来源: {source_type})")

        return jsonify({
            'code': 200,
            'msg': f'{data_loader.DOMAINS[domain]["name"]} 数据加载成功 ({source_type})',
            'filename': filename,
            'domain': domain,
            'filepath': dest_path,
            'source': source_type,
            'is_local': is_local
        })
    except Exception as e:
        logger.error(f"数据加载失败: {e}", exc_info=True)
        return jsonify({'code': 500, 'msg': f'数据加载失败: {str(e)}'})


@app.route('/api/domain-data/<domain>', methods=['GET'])
def get_domain_data(domain):
    """获取指定领域的数据预览"""
    try:
        include_text = request.args.get('include_text', 'false').lower() == 'true'

        if domain not in data_loader.DOMAINS:
            return jsonify({'code': 400, 'msg': f'未知领域: {domain}'})

        # 确保数据已下载，加锁
        with _data_loader_lock:
            data = data_loader.load_domain_data(domain, include_text=include_text)

        if include_text:
            df, text_data = data
        else:
            df = data
            text_data = {}

        # 获取数值列
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        # 准备响应数据
        preview_data = df.head(100).to_dict('records')

        # 统计信息（动态识别列名，不硬编码）
        date_cols = [c for c in df.columns if any(kw in c.lower() for kw in ['date','time','timestamp','start','end'])]
        anomaly_cols = [c for c in df.columns if any(kw in c.lower() for kw in ['anomaly','label','flag'])]
        stats = {
            'total_samples': len(df),
            'numeric_features': len(numeric_cols),
            'date_range': {
                'start': str(df[date_cols[0]].iloc[0]) if date_cols and len(df) > 0 else None,
                'end': str(df[date_cols[-1]].iloc[-1]) if date_cols and len(df) > 0 else None
            },
            'anomaly_count': int(df[anomaly_cols[0]].sum()) if anomaly_cols and df[anomaly_cols[0]].dtype in ['int64','float64'] else 0,
            'anomaly_ratio': float(df[anomaly_cols[0]].mean() * 100) if anomaly_cols and df[anomaly_cols[0]].dtype in ['int64','float64'] else 0
        }

        response = {
            'code': 200,
            'data': {
                'domain': domain,
                'domain_info': data_loader.DOMAINS[domain],
                'preview': preview_data,
                'columns': df.columns.tolist(),
                'numeric_columns': numeric_cols,
                'statistics': stats,
                'is_local': domain in data_loader.local_domains
            }
        }

        if include_text and text_data:
            response['data']['text_data'] = {
                'report_count': len(text_data.get('report', [])),
                'search_count': len(text_data.get('search', []))
            }

        return jsonify(response)

    except Exception as e:
        logger.error(f"获取数据失败: {e}", exc_info=True)
        return jsonify({'code': 500, 'msg': f'获取数据失败: {str(e)}'})


@app.route('/api/compare-domains', methods=['POST'])
def compare_domains():
    """比较多个领域的数据特征"""
    try:
        body = get_json()
        if not body:
            return jsonify({'code': 400, 'msg': '请求体不能为空'})

        domains = body.get('domains', [])
        if not domains or not isinstance(domains, list):
            return jsonify({'code': 400, 'msg': '请选择至少一个领域'})

        with _data_loader_lock:
            results = data_loader.compare_domains(domains)

        return jsonify({
            'code': 200,
            'data': results
        })
    except Exception as e:
        logger.error(f"比较失败: {e}")
        return jsonify({'code': 500, 'msg': f'比较失败: {str(e)}'})


@app.route('/api/upload-data', methods=['POST'])
def upload_data():
    """上传数据文件 (支持任意 CSV/Excel 格式，自动适配)"""
    if 'file' not in request.files:
        return jsonify({'code': 400, 'msg': '未选择文件'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'code': 400, 'msg': '文件名为空'})

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        # 校验数据质量
        try:
            df, meta = validate_csv_schema(file_path)
            logger.info(f"文件上传成功: {filename}, {meta['n_rows']}行×{meta['n_features']}特征")
            warning = ''
            if meta.get('zero_var_cols'):
                warning = f"已自动移除 {len(meta['zero_var_cols'])} 个方差为零的列"
            return jsonify({
                'code': 200,
                'msg': '上传成功' + (f'（{warning}）' if warning else ''),
                'filename': filename,
                'info': {
                    'n_samples': meta['n_rows'],
                    'n_features': meta['n_features'],
                    'feature_names': meta['feature_names'][:10]
                }
            })
        except ValidationError as e:
            # 清理无效文件
            try:
                os.remove(file_path)
            except Exception:
                pass
            logger.warning(f"文件校验失败: {filename}, error: {e}")
            return jsonify({'code': 400, 'msg': f'数据校验失败：{str(e)}'})
        except Exception as e:
            logger.warning(f"文件解析异常: {filename}, error: {e}")
            return jsonify({'code': 400,
                           'msg': f'文件格式异常：{str(e)}。请确保 CSV 使用 UTF-8 编码，数值列无中文混杂。'})

    return jsonify({'code': 400, 'msg': f'不支持的文件格式，仅支持: {", ".join(ALLOWED_EXTENSIONS)}'})


@app.route('/api/delete-data', methods=['POST'])
def delete_data():
    """删除数据文件"""
    try:
        body = get_json()
        if not body:
            return jsonify({'code': 400, 'msg': '请求体不能为空'})

        filename = body.get('filename', '')
        if not filename or not isinstance(filename, str):
            return jsonify({'code': 400, 'msg': '文件名不能为空'})

        # 使用安全路径拼接防止路径穿越
        file_path = safe_path_join(app.config['UPLOAD_FOLDER'], filename)

        if os.path.exists(file_path):
            os.remove(file_path)
            logger.info(f"文件删除成功: {filename}")
            return jsonify({'code': 200, 'msg': '删除成功'})

        return jsonify({'code': 404, 'msg': '文件不存在'})
    except ValueError as e:
        return jsonify({'code': 400, 'msg': str(e)})
    except Exception as e:
        logger.error(f"删除文件失败: {e}")
        return jsonify({'code': 500, 'msg': f'删除失败: {str(e)}'})


@app.route('/api/preview-data', methods=['GET'])
def preview_data():
    """获取数据预览"""
    filename = request.args.get('filename', '')
    if not filename:
        return jsonify({'code': 400, 'msg': '文件名不能为空'})

    try:
        file_path = safe_path_join(app.config['UPLOAD_FOLDER'], filename)
    except ValueError as e:
        return jsonify({'code': 400, 'msg': str(e)})

    if not os.path.exists(file_path):
        return jsonify({'code': 404, 'msg': '文件不存在'})

    try:
        # 读取数据
        data, info = data_loader.load_timemmd_data(file_path)

        # 读取原始 DataFrame 用于预览
        if filename.endswith('.csv'):
            df = pd.read_csv(file_path)
        else:
            df = pd.read_excel(file_path)

        # 获取数据信息
        response_data = {
            'rows': len(df),
            'cols': len(df.columns),
            'columns': df.columns.tolist(),
            'dtypes': {str(col): str(dtype) for col, dtype in df.dtypes.items()},
            'head': df.head(10).to_dict('records'),
            'describe': df.describe().to_dict(),
            'domain': info.get('domain', 'Unknown'),
            'date_range': info.get('date_range', {})
        }

        return jsonify({'code': 200, 'data': response_data})
    except Exception as e:
        logger.error(f"预览失败: {e}", exc_info=True)
        return jsonify({'code': 500, 'msg': f'预览失败: {str(e)}'})


@app.route('/api/train-model', methods=['POST'])
def train_model():
    """训练模型"""
    try:
        body = get_json()
        if not body:
            return jsonify({'code': 400, 'msg': '请求体不能为空'})

        # 校验文件名
        filename = body.get('filename', '')
        if not filename or not isinstance(filename, str):
            return jsonify({'code': 400, 'msg': '数据集文件名不能为空'})

        try:
            file_path = safe_path_join(app.config['UPLOAD_FOLDER'], filename)
        except ValueError as e:
            return jsonify({'code': 400, 'msg': str(e)})

        if not os.path.exists(file_path):
            return jsonify({'code': 404, 'msg': f'数据文件不存在: {filename}'})

        # ===== 文件有效性前置校验（在加载 TensorFlow 之前）=====
        # 1. 文件大小校验
        file_size = os.path.getsize(file_path)
        if file_size == 0:
            return jsonify({'code': 400, 'msg': '数据集文件为空（0 字节），请检查文件内容'})

        # 2. 快速行数检查（不依赖 Pandas）
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                header = f.readline()
                first_data = f.readline()
            if not first_data or not first_data.strip():
                return jsonify({'code': 400, 'msg': '数据集只有表头没有数据行，请上传包含实际数据的 CSV 文件'})
        except Exception as e:
            return jsonify({'code': 400, 'msg': f'无法读取数据集文件：{str(e)}'})

        # 3. 数据质量预检
        try:
            _, train_meta = validate_csv_schema(file_path)
        except ValidationError as e:
            return jsonify({'code': 400, 'msg': f'数据校验失败：{str(e)}'})

        # 校验训练参数
        cleaned_params, err_msg = validate_train_params(body)
        if err_msg:
            return jsonify({'code': 400, 'msg': f'参数校验失败: {err_msg}'})

        epochs = cleaned_params['epochs']
        batch_size = cleaned_params['batch_size']
        latent_dim = cleaned_params['latent_dim']
        timesteps = cleaned_params['timesteps']

        logger.info(f"开始训练: file={filename}, epochs={epochs}, "
                    f"batch={batch_size}, latent={latent_dim}, timesteps={timesteps}")

        # 训练（懒加载 TensorFlow）
        train_fn = _get_train_fn()
        result = train_fn(
            file_path,
            epochs=epochs,
            batch_size=batch_size,
            latent_dim=latent_dim,
            timesteps=timesteps
        )

        # 保存结果到临时文件
        result_path = os.path.join(app.config['TEMP_FOLDER'], 'train_result.json')
        with open(result_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False)

        logger.info(f"训练完成: 耗时={result.get('train_time', 0)}s, "
                    f"异常数={result.get('anomaly_count', 0)}, "
                    f"轮廓系数={result.get('silhouette_score', -1)}")

        # 训练结束后释放 TensorFlow 资源，避免服务长期占用 1GB+ 内存
        try:
            import tensorflow as tf
            tf.keras.backend.clear_session()
            gc.collect()
            logger.info('TensorFlow 资源已释放')
        except Exception:
            pass

        return jsonify({'code': 200, 'msg': '训练完成', 'data': result})

    except ValueError as e:
        return jsonify({'code': 400, 'msg': str(e)})
    except Exception as e:
        logger.error(f"训练失败: {e}", exc_info=True)
        return jsonify({'code': 500, 'msg': f'训练失败: {str(e)}'})


@app.route('/api/get-latent-data', methods=['GET'])
def get_latent_data():
    """获取潜空间数据（可视化）"""
    result_path = os.path.join(app.config['TEMP_FOLDER'], 'train_result.json')
    if not os.path.exists(result_path):
        return jsonify({'code': 404, 'msg': '暂无训练结果，请先完成模型训练'})

    try:
        with open(result_path, 'r', encoding='utf-8') as f:
            result = json.load(f)

        # 整理统计指标
        stats = {
            'recon_error_mean': result.get('recon_error_mean', 0),
            'recon_error_std': result.get('recon_error_std', 0),
            'anomaly_count': result.get('anomaly_count', 0),
            'anomaly_ratio': result.get('anomaly_ratio', 0),
            'silhouette_score': result.get('silhouette_score', 0),
            'calinski_score': result.get('calinski_score', 0),
            'davies_bouldin_score': result.get('davies_bouldin_score', 0),
            'latent_distance_mean': result.get('latent_distance_mean', 0),
            'train_time': result.get('train_time', 0),
            'epochs': result.get('epochs', 0),
            'n_samples': result.get('n_samples', 0),
            'n_features': result.get('n_features', 0),
            'n_sequences': result.get('n_sequences', 0),
            'domain': result.get('domain', 'Unknown'),
            'latent_dim': result.get('latent_dim', 0)
        }

        return jsonify({
            'code': 200,
            'data': {
                'stats': stats,
                'z_2d': result.get('z_2d', []),
                'z_3d': result.get('z_3d', []),
                'anomaly_score': result.get('anomaly_score_list', []),
                'cluster_labels': result.get('cluster_labels', []),
                'cluster_names': result.get('cluster_names', {}),
                'cluster_profiles': result.get('cluster_profiles', {}),
                'loss_history': result.get('loss_history', []),
                'val_loss_history': result.get('val_loss_history', []),
                'recon_loss_history': result.get('recon_loss_history', []),
                'kl_loss_history': result.get('kl_loss_history', []),
                'feature_importance': result.get('feature_importance', {}),
                'recon_error_list': result.get('recon_error_list', []),
                'anomaly_threshold': result.get('anomaly_threshold', 0.5),
                'early_stopped': result.get('early_stopped', False),
                'domain': result.get('domain', 'Unknown'),
                'anomaly_score_list': result.get('anomaly_score_list', []),
                'recon_samples': result.get('recon_samples', {}),
                'model_id': result.get('model_id', None)
            }
        })
    except Exception as e:
        logger.error(f"获取潜空间数据失败: {e}", exc_info=True)
        return jsonify({'code': 500, 'msg': f'读取训练结果失败: {str(e)}'})


@app.route('/api/reduce-latent', methods=['POST'])
def reduce_latent():
    """切换降维方法：UMAP / t-SNE / PCA"""
    result_path = os.path.join(app.config['TEMP_FOLDER'], 'train_result.json')
    if not os.path.exists(result_path):
        return jsonify({'code': 404, 'msg': '暂无训练结果'})

    try:
        body = get_json()
        method = body.get('method', 'pca')
        params = body.get('params', {})

        with open(result_path, 'r', encoding='utf-8') as f:
            result = json.load(f)

        z_mean_data = result.get('z_2d', [])
        if not z_mean_data:
            return jsonify({'code': 400, 'msg': '潜空间数据为空'})

        z_raw = np.array(z_mean_data)
        latent_dim = result.get('latent_dim', z_raw.shape[1])
        n_samples = z_raw.shape[0]

        if method == 'umap' and HAS_UMAP:
            n_neighbors = int(params.get('n_neighbors', min(30, max(5, n_samples // 10))))
            min_dist = float(params.get('min_dist', 0.1))
            reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors,
                               min_dist=min_dist, random_state=42)
            z_2d = reducer.fit_transform(z_raw)
        elif method == 'tsne':
            perplexity = float(params.get('perplexity', min(30, max(5, n_samples // 5))))
            reducer = TSNE(n_components=2, perplexity=perplexity, random_state=42)
            z_2d = reducer.fit_transform(z_raw)
        else:
            # PCA / default: use first 2 dims
            reducer = PCA(n_components=2)
            z_2d = reducer.fit_transform(z_raw)

        return jsonify({
            'code': 200,
            'data': {
                'method': method,
                'z_2d': z_2d.tolist(),
                'explained_variance': float(getattr(reducer, 'explained_variance_ratio_', [0, 0]).sum()) if hasattr(reducer, 'explained_variance_ratio_') else None
            }
        })
    except Exception as e:
        logger.error(f"降维失败: {e}", exc_info=True)
        return jsonify({'code': 500, 'msg': str(e)})


@app.route('/api/report-html', methods=['GET'])
def report_html():
    """生成智能分析报告 HTML"""
    result_path = os.path.join(app.config['TEMP_FOLDER'], 'train_result.json')
    if not os.path.exists(result_path):
        return jsonify({'code': 404, 'msg': '暂无训练结果'})

    try:
        with open(result_path, 'r', encoding='utf-8') as f:
            r = json.load(f)

        sil = r.get('silhouette_score', 0)
        recon = r.get('recon_error_mean', 0)
        ar = r.get('anomaly_ratio', 0)
        ttime = r.get('train_time', 0)
        epochs = r.get('epochs', 0)
        domain = r.get('domain', 'Unknown')
        n_seq = r.get('n_sequences', 0)
        n_feat = r.get('n_features', 0)
        anom_count = r.get('anomaly_count', 0)
        loss = r.get('loss_history', [])
        val_loss = r.get('val_loss_history', [])
        cluster_names = r.get('cluster_names', {})
        cluster_profiles = r.get('cluster_profiles', {})

        final_loss = loss[-1] if loss else 0
        final_val = val_loss[-1] if val_loss else 0

        if sil > 0.5 and recon < 0.5 and ar < 5:
            grade, color = 'A (优秀)', '#00B42A'
        elif sil > 0.3 and recon < 1.0 and ar < 15:
            grade, color = 'B (良好)', '#165DFF'
        elif sil > 0.15 or recon < 2.0:
            grade, color = 'C (一般)', '#FF7D00'
        else:
            grade, color = 'D (需优化)', '#F53F3F'

        cluster_html = ''
        for c, name in cluster_names.items():
            p = cluster_profiles.get(c, {})
            cluster_html += f'''
            <tr>
                <td>{name}</td>
                <td>{p.get('size', '-')}</td>
                <td>{p.get('ratio', '-')}%</td>
                <td>{p.get('anomaly_ratio', '-')}%</td>
            </tr>'''

        html = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>LSTM-VAE 智能分析报告 — {domain}</title>
<style>
*{{margin:0;padding:0;box-sizing:border-box}}
body{{font-family:"Microsoft YaHei",sans-serif;background:#f5f6fa;color:#1D2129;padding:40px}}
.container{{max-width:900px;margin:0 auto}}
h1{{font-size:24px;margin-bottom:8px}}
h2{{font-size:18px;color:#4E5969;margin:24px 0 12px;border-bottom:2px solid #165DFF;padding-bottom:8px}}
.card{{background:white;border-radius:12px;padding:24px;margin-bottom:16px;box-shadow:0 2px 8px rgba(0,0,0,0.06)}}
.metrics{{display:flex;flex-wrap:wrap;gap:12px}}
.metric{{flex:1;min-width:140px;text-align:center;padding:16px;background:#f8f9ff;border-radius:8px}}
.metric .val{{font-size:28px;font-weight:700;color:#165DFF}}
.metric .lbl{{font-size:12px;color:#86909C;margin-top:4px}}
table{{width:100%;border-collapse:collapse;margin-top:12px}}
th,td{{padding:10px 14px;text-align:left;border-bottom:1px solid #E5E6EB}}
th{{background:#f8f9ff;font-weight:600;font-size:13px}}
td{{font-size:13px}}
.grade{{display:inline-block;font-size:36px;font-weight:800;color:{color};margin:8px 0}}
.footer{{text-align:center;color:#C9CDD4;font-size:12px;margin-top:32px}}
@media print{{body{{background:white;padding:20px}}}}
</style>
</head>
<body>
<div class="container">
<h1>📊 LSTM-VAE 潜空间分析报告</h1>
<p style="color:#86909C">数据集: {domain} | 生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}</p>

<div class="card">
    <h2>综合评级</h2>
    <div class="grade">{grade}</div>
    <p style="margin-top:8px;color:#4E5969">训练耗时 {ttime}s，完成 {epochs} 轮 | 最终 Loss: {final_loss:.4f}</p>
</div>

<div class="card">
    <h2>核心指标</h2>
    <div class="metrics">
        <div class="metric"><div class="val">{sil:.3f}</div><div class="lbl">轮廓系数</div></div>
        <div class="metric"><div class="val">{recon:.4f}</div><div class="lbl">重构误差 MSE</div></div>
        <div class="metric"><div class="val">{ar:.1f}%</div><div class="lbl">异常占比</div></div>
        <div class="metric"><div class="val">{anom_count}</div><div class="lbl">异常样本数</div></div>
        <div class="metric"><div class="val">{n_seq}</div><div class="lbl">序列样本</div></div>
        <div class="metric"><div class="val">{n_feat}</div><div class="lbl">特征维度</div></div>
    </div>
</div>

<div class="card">
    <h2>模式簇分析</h2>
    <table>
        <thead><tr><th>模式簇</th><th>样本数</th><th>占比</th><th>异常率</th></tr></thead>
        <tbody>{cluster_html}</tbody>
    </table>
</div>

<div class="card">
    <h2>损失分解</h2>
    <p>训练损失: {final_loss:.4f} | 验证损失: {final_val:.4f} | 间隙: {abs(final_loss-final_val):.4f}</p>
    <p style="margin-top:8px;color:#86909C;font-size:13px">
        模型在 {domain} 数据集上进行了 {epochs} 轮训练。最终损失值反映了特征压缩与重构保真之间的平衡。
    </p>
</div>

<div class="footer">
    <p>本报告由 LSTM-VAE 潜空间可视分析系统自动生成</p>
    <p>训练参数: latent_dim={r.get('latent_dim','?')}, timesteps={r.get('timesteps','?')}</p>
</div>
</div>
</body>
</html>'''
        return html, 200, {'Content-Type': 'text/html; charset=utf-8'}

    except Exception as e:
        logger.error(f"生成报告失败: {e}", exc_info=True)
        return jsonify({'code': 500, 'msg': str(e)})


@app.route('/api/export-result', methods=['GET'])
def export_result():
    """导出分析结果"""
    result_path = os.path.join(app.config['TEMP_FOLDER'], 'train_result.json')
    if not os.path.exists(result_path):
        return jsonify({'code': 404, 'msg': '暂无训练结果'})

    try:
        # 读取结果并生成 CSV
        with open(result_path, 'r', encoding='utf-8') as f:
            result = json.load(f)

        recon_errors = result.get('recon_error_list', [])
        anomaly_scores = result.get('anomaly_score_list', [])
        cluster_labels = result.get('cluster_labels', [])
        z_2d = result.get('z_2d', [])
        threshold = result.get('anomaly_threshold', 0.5)

        export_data = pd.DataFrame({
            'recon_error': recon_errors if recon_errors else [],
            'anomaly_score': anomaly_scores if anomaly_scores else [],
            'cluster_label': cluster_labels if cluster_labels else [],
            'is_anomaly': [1 if s > threshold else 0 for s in anomaly_scores] if anomaly_scores else [],
            'latent_dim_1': [z[0] if len(z) > 0 else 0 for z in z_2d] if z_2d else [],
            'latent_dim_2': [z[1] if len(z) > 1 else 0 for z in z_2d] if z_2d else []
        })

        export_path = os.path.join(app.config['TEMP_FOLDER'], 'analysis_result.csv')
        export_data.to_csv(export_path, index=False, encoding='utf-8-sig')

        return send_file(export_path, as_attachment=True, download_name='lstm_vae_analysis.csv')
    except Exception as e:
        logger.error(f"导出失败: {e}", exc_info=True)
        return jsonify({'code': 500, 'msg': f'导出失败: {str(e)}'})


@app.route('/api/files', methods=['GET'])
def get_files():
    """获取已上传的文件列表"""
    try:
        files = [f for f in os.listdir(UPLOAD_FOLDER) if allowed_file(f)]
        return jsonify({'code': 200, 'data': {'files': files}})
    except Exception as e:
        logger.error(f"获取文件列表失败: {e}")
        return jsonify({'code': 500, 'msg': str(e)})


@app.route('/api/system-status', methods=['GET'])
def system_status():
    """获取系统状态"""
    try:
        files = [f for f in os.listdir(UPLOAD_FOLDER) if allowed_file(f)]

        with _data_loader_lock:
            domains = data_loader.get_available_domains()

        downloaded_domains = [d for d in domains if d.get('downloaded', False)]
        local_domains = [d for d in domains if d.get('local_available', False)]

        # 检查是否有训练结果
        result_path = os.path.join(app.config['TEMP_FOLDER'], 'train_result.json')
        has_result = os.path.exists(result_path)

        status = {
            'uploaded_files': len(files),
            'available_domains': len(domains),
            'downloaded_domains': len(downloaded_domains),
            'local_domains': len(local_domains),
            'timemmd_path': TIMEMMD_DATASET_PATH,
            'has_train_result': has_result
        }

        if has_result:
            with open(result_path, 'r', encoding='utf-8') as f:
                result = json.load(f)
            status['last_train'] = {
                'domain': result.get('domain', 'Unknown'),
                'train_time': result.get('train_time', 0),
                'anomaly_count': result.get('anomaly_count', 0),
                'silhouette_score': result.get('silhouette_score', 0)
            }

        return jsonify({'code': 200, 'data': status})
    except Exception as e:
        logger.error(f"获取系统状态失败: {e}")
        return jsonify({'code': 500, 'msg': str(e)})


# -------------------------- 错误处理 --------------------------

@app.errorhandler(400)
def bad_request(e):
    return jsonify({'code': 400, 'msg': '请求参数错误'}), 400


@app.errorhandler(404)
def not_found(e):
    return jsonify({'code': 404, 'msg': '接口不存在'}), 404


@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({'code': 405, 'msg': '不支持的请求方法'}), 405


@app.errorhandler(413)
def entity_too_large(e):
    return jsonify({'code': 413, 'msg': f'文件大小超过限制 ({MAX_FILE_SIZE // (1024*1024)}MB)'}), 413


@app.errorhandler(500)
def server_error(e):
    logger.error(f"服务器内部错误: {e}")
    return jsonify({'code': 500, 'msg': '服务器内部错误，请检查后端日志'}), 500


@app.errorhandler(Exception)
def handle_unexpected(e):
    """全局兜底 — 所有未捕获异常统一返回中文 JSON"""
    logger.error(f"未捕获异常: {type(e).__name__}: {e}", exc_info=True)
    return jsonify({'code': 500, 'msg': f'服务器异常（{type(e).__name__}），请联系管理员'}), 500


# 全局异常捕获
@app.before_request
def log_request():
    """记录所有请求"""
    logger.debug(f"{request.method} {request.path} from {request.remote_addr}")


# 主函数
if __name__ == '__main__':
    # 解析命令行参数：--port PORT  或  --offline
    import argparse
    parser = argparse.ArgumentParser(description='LSTM-VAE 潜空间可视分析系统')
    parser.add_argument('--port', type=int, default=int(os.environ.get('LATENT_VIZ_PORT', 5000)),
                       help='服务器端口（默认 5000）')
    parser.add_argument('--offline', action='store_true', help='强制离线模式')
    args = parser.parse_args()

    PORT = args.port

    if args.offline:
        import builtins
        globals()['IS_ONLINE'] = False
        logger.info('强制离线模式已启用')

    # 端口冲突自动检测（300ms 快速验证）
    import socket
    def is_port_in_use(port):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            return s.connect_ex(('127.0.0.1', port)) == 0

    if is_port_in_use(PORT):
        logger.warning(f'端口 {PORT} 已被占用，尝试备用端口...')
        for alt_port in range(PORT + 1, PORT + 11):
            if not is_port_in_use(alt_port):
                logger.info(f'切换到备用端口: {alt_port}')
                PORT = alt_port
                break
        else:
            logger.error(f'端口 {PORT}~{PORT+10} 均被占用，请手动释放端口后再试')
            print(f'[ERROR] 端口 {PORT}~{PORT+10} 均被占用')
            print('        请关闭占用端口的程序后重试')
            print('        或使用命令: netstat -ano | findstr :5000 查看占用进程')
            sys.exit(1)

    # ==== 启动 LOGO ====
    if sys.platform == 'win32':
        import ctypes
        ctypes.windll.kernel32.SetConsoleTitleW('LSTM-VAE Visual System')

    logo = r"""
    _     ____   __  __   _____ _      __     ______    ___   ____  
   / \   / ___| |  \/  | | ____| |     \ \   / /\ \  / / \ |___ \ 
  / _ \  \___ \ | |\/| | |  _| | |      \ \ / /  \ \/\/ / _ \  __) |
 / ___ \  ___) || |  | | | |___| |___    \ V /    \_/\_/ ___ \/ __/ 
/_/   \_\|____/ |_|  |_| |_____|_____|    \_/     (_)_(_)_/  \_\___|
"""
    for line in logo.strip().split('\n'):
        logger.info(line)

    logger.info(f'服务地址   http://127.0.0.1:{PORT}')
    logger.info(f'离线模式   {"ON" if not IS_ONLINE else "OFF"}')
    logger.info(f'TensorFlow {"已预加载" if _tf_loaded else "按需加载（首次训练触发）"}')
    logger.info('-' * 60)

    # run.bat 负责浏览器打开，此处仅作提示
    logger.info(f'就绪 - 请访问 http://127.0.0.1:{PORT}/splash')

    # 注册退出清理函数，释放资源
    def _cleanup():
        logger.info('正在释放资源...')
        gc.collect()
        if _tf_loaded:
            try: 
                import tensorflow as tf
                tf.keras.backend.clear_session()
                logger.info('TensorFlow session 已释放')
            except Exception:
                pass
        try:
            import matplotlib.pyplot as plt
            plt.close('all')
            logger.info('Matplotlib figures 已释放')
        except Exception:
            pass
        logger.info('资源释放完成')
    atexit.register(_cleanup)

    app.run(debug=False, host='0.0.0.0', port=PORT, threaded=True)
