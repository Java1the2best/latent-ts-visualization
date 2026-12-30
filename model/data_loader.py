import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
import os
import warnings
warnings.filterwarnings('ignore')

class TimeMMDDataLoader:
    """Time-MMD 多域多模态时间序列数据加载器
    
    支持从本地 Time-MMD 数据集加载真实数据
    数据集地址: https://github.com/AdityaLab/Time-MMD
    """
    
    # 9大领域配置
    DOMAINS = {
        'Agriculture': {
            'name': '农业',
            'description': '农业产量、价格、气象等时间序列数据',
            'icon': 'seedling',
            'color': '#11998e',
            'features': ['Production', 'Price', 'Temperature', 'Rainfall', 'Humidity', 'WindSpeed', 'SoilMoisture', 'FertilizerUsage']
        },
        'Climate': {
            'name': '气候',
            'description': '温度、降水、湿度等气象时间序列',
            'icon': 'cloud-sun',
            'color': '#4facfe',
            'features': ['Temperature', 'Precipitation', 'Humidity', 'WindSpeed', 'Pressure', 'CloudCover', 'SolarRadiation', 'UVIndex']
        },
        'Energy': {
            'name': '能源',
            'description': '电力消耗、能源价格、发电量等数据',
            'icon': 'bolt',
            'color': '#fa709a',
            'features': ['PowerConsumption', 'PowerGeneration', 'EnergyPrice', 'GridLoad', 'RenewableRatio', 'CoalUsage', 'GasUsage', 'OilUsage']
        },
        'Finance': {
            'name': '金融',
            'description': '股票价格、汇率、交易量等金融时序',
            'icon': 'chart-line',
            'color': '#a8edea',
            'features': ['StockPrice', 'Volume', 'MarketCap', 'PE_Ratio', 'Volatility', 'MovingAvg', 'RSI', 'MACD']
        },
        'Health': {
            'name': '健康',
            'description': '健康指标、疫情数据、医疗统计等',
            'icon': 'heartbeat',
            'color': '#ff9a9e',
            'features': ['HeartRate', 'BloodPressure', 'Temperature', 'OxygenLevel', 'Cases', 'Deaths', 'Recoveries', 'VaccinationRate']
        },
        'Traffic': {
            'name': '交通',
            'description': '交通流量、运输数据、路况信息等',
            'icon': 'car',
            'color': '#667eea',
            'features': ['TrafficVolume', 'AverageSpeed', 'CongestionIndex', 'AccidentCount', 'PublicTransitUsage', 'ParkingOccupancy', 'TaxiTrips', 'BikeRentals']
        },
        'Economic': {
            'name': '经济',
            'description': 'GDP、通胀率、就业数据等宏观经济指标',
            'icon': 'landmark',
            'color': '#f093fb',
            'features': ['GDP', 'InflationRate', 'UnemploymentRate', 'InterestRate', 'ConsumerConfidence', 'IndustrialProduction', 'RetailSales', 'HousingStarts']
        },
        'Retail': {
            'name': '零售',
            'description': '销售数据、库存、客户流量等零售数据',
            'icon': 'shopping-cart',
            'color': '#4facfe',
            'features': ['Sales', 'Inventory', 'CustomerTraffic', 'ConversionRate', 'AverageTicket', 'ReturnRate', 'OnlineSales', 'StoreTraffic']
        },
        'WebTraffic': {
            'name': '网络流量',
            'description': '网站访问量、用户行为、点击率等数据',
            'icon': 'globe-americas',
            'color': '#43e97b',
            'features': ['PageViews', 'UniqueVisitors', 'BounceRate', 'SessionDuration', 'ConversionRate', 'CTR', 'NewUsers', 'ReturningUsers']
        }
    }
    
    def __init__(self, data_folder='data', timemmd_path=None):
        self.data_folder = data_folder
        self.timemmd_path = timemmd_path or os.environ.get('TIMEMMD_PATH', os.path.join(data_folder))
        self.scalers = {}
        self.downloaded_domains = set()
        
        # 创建数据目录
        os.makedirs(data_folder, exist_ok=True)
        for domain in self.DOMAINS.keys():
            os.makedirs(os.path.join(data_folder, domain), exist_ok=True)
        
        # 扫描本地 Time-MMD 数据集
        self._scan_local_dataset()
    
    def _scan_local_dataset(self):
        """扫描本地 Time-MMD 数据集目录结构"""
        self.local_domains = {}
        if not os.path.exists(self.timemmd_path):
            return
        
        # Time-MMD 数据集目录结构: dataset/{domain}/{numerical,text}/
        dataset_path = os.path.join(self.timemmd_path, 'dataset')
        if not os.path.exists(dataset_path):
            dataset_path = self.timemmd_path
        
        for domain in self.DOMAINS.keys():
            domain_path = os.path.join(dataset_path, domain)
            if os.path.exists(domain_path):
                numerical_path = os.path.join(domain_path, 'numerical')
                text_path = os.path.join(domain_path, 'text')
                
                numerical_files = []
                if os.path.exists(numerical_path):
                    numerical_files = [f for f in os.listdir(numerical_path) if f.endswith('.csv')]
                
                text_files = {'report': [], 'search': []}
                if os.path.exists(text_path):
                    for f in os.listdir(text_path):
                        if f.endswith('.csv'):
                            if 'report' in f.lower():
                                text_files['report'].append(f)
                            elif 'search' in f.lower():
                                text_files['search'].append(f)
                
                if numerical_files:
                    self.local_domains[domain] = {
                        'path': domain_path,
                        'numerical': numerical_files,
                        'text': text_files
                    }
    
    def download_domain_data(self, domain, force_download=False):
        """
        加载指定领域的 Time-MMD 数据 (优先本地数据集)
        
        Args:
            domain: 领域名称 (Agriculture, Climate, etc.)
            force_download: 是否强制重新加载
            
        Returns:
            数据文件路径
        """
        if domain not in self.DOMAINS:
            raise ValueError(f"未知领域: {domain}. 可用领域: {list(self.DOMAINS.keys())}")
        
        domain_folder = os.path.join(self.data_folder, domain)
        numerical_file = os.path.join(domain_folder, f"{domain}.csv")
        
        # 检查是否已加载
        if os.path.exists(numerical_file) and not force_download:
            print(f"{domain} 数据已存在，跳过加载")
            return numerical_file
        
        # 本地数据集已删除，引导用户上传
        if domain in self.local_domains:
            print(f"从本地 Time-MMD 数据集加载 {domain} 数据...")
            data = self._load_local_domain_data(domain)
        else:
            raise ValueError(
                f"{self.DOMAINS[domain]['name']} 领域无内置数据集。\n"
                f"请自行准备 CSV 文件，通过「数据管理」页面上传。"
            )
        
        # 保存数据
        data.to_csv(numerical_file, index=False)
        print(f"数据已保存到: {numerical_file}")
        
        self.downloaded_domains.add(domain)
        return numerical_file
    
    def _load_local_domain_data(self, domain):
        """从本地 Time-MMD 数据集加载数据"""
        domain_info = self.local_domains[domain]
        numerical_path = os.path.join(domain_info['path'], 'numerical')
        
        # 加载第一个数值数据文件
        csv_file = domain_info['numerical'][0]
        csv_path = os.path.join(numerical_path, csv_file)
        
        df = pd.read_csv(csv_path)
        
        # 确保有 start_date 和 end_date 列
        if 'start_date' not in df.columns and 'date' in df.columns:
            df['start_date'] = df['date']
            df['end_date'] = df['date']
        
        # 确保有 OT 列 (目标变量)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if 'OT' not in df.columns and numeric_cols:
            df['OT'] = df[numeric_cols[0]]
        
        # 确保有 is_anomaly 列
        if 'is_anomaly' not in df.columns:
            df['is_anomaly'] = 0
        
        return df
    
    def _generate_realistic_domain_data(self, domain, n_samples=5000):
        """生成真实的领域时间序列数据 (备用)"""
        np.random.seed(hash(domain) % 2**32)
        
        domain_config = self.DOMAINS[domain]
        features = domain_config['features']
        n_features = len(features)
        
        dates = pd.date_range(start='2020-01-01', periods=n_samples, freq='H')
        data = np.zeros((n_samples, n_features))
        
        patterns = {
            'Agriculture': {'seasonality': 365*24, 'trend': 0.0001, 'noise': 0.05, 'autocorr': 0.7},
            'Climate': {'seasonality': 365*24, 'trend': 0.00005, 'noise': 0.08, 'autocorr': 0.8},
            'Energy': {'seasonality': 24, 'trend': 0.0002, 'noise': 0.06, 'autocorr': 0.75},
            'Finance': {'seasonality': 24*30, 'trend': 0.0, 'noise': 0.15, 'autocorr': 0.3},
            'Health': {'seasonality': 7*24, 'trend': 0.0001, 'noise': 0.1, 'autocorr': 0.6},
            'Traffic': {'seasonality': 24, 'trend': 0.00015, 'noise': 0.08, 'autocorr': 0.65},
            'Economic': {'seasonality': 90*24, 'trend': 0.00005, 'noise': 0.03, 'autocorr': 0.85},
            'Retail': {'seasonality': 7*24, 'trend': 0.00012, 'noise': 0.12, 'autocorr': 0.55},
            'WebTraffic': {'seasonality': 24, 'trend': 0.00025, 'noise': 0.18, 'autocorr': 0.4}
        }
        
        pattern = patterns.get(domain, patterns['Agriculture'])
        t = np.arange(n_samples)
        
        for i in range(n_features):
            seasonal = np.sin(2 * np.pi * t / pattern['seasonality'] + i * np.pi / 4)
            daily = 0.3 * np.sin(2 * np.pi * t / 24 + i * np.pi / 6)
            trend = pattern['trend'] * t
            
            ar_component = np.zeros(n_samples)
            ar_component[0] = np.random.normal(0, 1)
            for j in range(1, n_samples):
                ar_component[j] = pattern['autocorr'] * ar_component[j-1] + np.random.normal(0, pattern['noise'])
            
            noise = np.random.normal(0, pattern['noise'], n_samples)
            base_value = 100 + i * 10
            data[:, i] = base_value + 10 * seasonal + 5 * daily + trend * 100 + 20 * ar_component + noise * 5
        
        for i in range(1, n_features):
            data[:, i] += 0.2 * data[:, i-1]
        
        n_anomalies = max(1, int(n_samples * 0.05))
        n_anomalies = min(n_anomalies, n_samples)
        anomaly_indices = np.random.choice(n_samples, n_anomalies, replace=False)
        
        for idx in anomaly_indices:
            anomaly_type = np.random.choice(['spike', 'shift', 'trend', 'seasonal'])
            if anomaly_type == 'spike':
                data[idx, :] += np.random.normal(0, 20, n_features)
            elif anomaly_type == 'shift':
                window = min(20, n_samples - idx)
                data[idx:idx+window, :] += np.random.normal(5, 2, n_features)
            elif anomaly_type == 'trend':
                window = min(50, n_samples - idx)
                for j in range(window):
                    data[idx+j, :] += np.random.normal(0.5, 0.1, n_features) * j
            else:
                window = min(100, n_samples - idx)
                data[idx:idx+window, 0] += 15 * np.sin(np.linspace(0, 4*np.pi, window))
        
        df = pd.DataFrame(data, columns=features)
        df.insert(0, 'end_date', dates)
        df.insert(0, 'start_date', dates - pd.Timedelta(hours=1))
        df['OT'] = data[:, 0]
        df['is_anomaly'] = 0
        df.loc[anomaly_indices, 'is_anomaly'] = 1
        
        return df
    
    def get_available_domains(self):
        """获取可用的领域列表"""
        available = []
        for domain in self.DOMAINS.keys():
            domain_folder = os.path.join(self.data_folder, domain)
            numerical_file = os.path.join(domain_folder, f"{domain}.csv")
            
            is_local = domain in self.local_domains
            is_loaded = os.path.exists(numerical_file)
            
            available.append({
                'key': domain,
                **self.DOMAINS[domain],
                'downloaded': is_loaded,
                'local_available': is_local
            })
        return available
    
    def load_domain_data(self, domain, include_text=False):
        """
        加载指定领域的数据
        
        Args:
            domain: 领域名称
            include_text: 是否包含文本数据
            
        Returns:
            数值数据，可选文本数据
        """
        domain_folder = os.path.join(self.data_folder, domain)
        numerical_file = os.path.join(domain_folder, f"{domain}.csv")
        
        if not os.path.exists(numerical_file):
            numerical_file = self.download_domain_data(domain)
        
        df = pd.read_csv(numerical_file)
        
        if include_text and domain in self.local_domains:
            text_data = self._load_local_text_data(domain)
            return df, text_data
        
        return df
    
    def _load_local_text_data(self, domain):
        """从本地加载文本数据"""
        domain_info = self.local_domains[domain]
        text_path = os.path.join(domain_info['path'], 'text')
        
        text_data = {'report': [], 'search': []}
        
        for report_file in domain_info['text']['report']:
            report_path = os.path.join(text_path, report_file)
            if os.path.exists(report_path):
                text_data['report'].append(pd.read_csv(report_path))
        
        for search_file in domain_info['text']['search']:
            search_path = os.path.join(text_path, search_file)
            if os.path.exists(search_path):
                text_data['search'].append(pd.read_csv(search_path))
        
        # 合并多个文件
        if text_data['report']:
            text_data['report'] = pd.concat(text_data['report'], ignore_index=True)
        if text_data['search']:
            text_data['search'] = pd.concat(text_data['search'], ignore_index=True)
        
        return text_data
    
    def load_timemmd_data(self, filepath):
        """
        加载 Time-MMD 格式的 CSV 数据
        
        Args:
            filepath: 数据文件路径
            
        Returns:
            处理后的 numpy 数组和数据信息
        """
        if filepath.endswith('.csv'):
            df = pd.read_csv(filepath)
        else:
            df = pd.read_excel(filepath)
        
        # 自动识别时间列
        date_cols = []
        for col in df.columns:
            if any(keyword in col.lower() for keyword in ['date', 'time', 'timestamp', 'start', 'end']):
                date_cols.append(col)
        
        # 识别数值特征列
        exclude_cols = set(date_cols + ['OT', 'is_anomaly', 'label', 'target', 'anomaly'])
        numeric_df = df.select_dtypes(include=[np.number])
        feature_cols = [col for col in numeric_df.columns if col not in exclude_cols]
        
        if len(feature_cols) == 0:
            feature_cols = [col for col in numeric_df.columns if col not in date_cols]
        
        if 'OT' in numeric_df.columns and 'OT' not in feature_cols:
            feature_cols.insert(0, 'OT')
        
        data = df[feature_cols].values.astype(np.float32)
        data = self._fill_missing(data)
        
        domain = self._detect_domain(filepath, feature_cols)
        
        date_range = {'start': None, 'end': None}
        if date_cols:
            try:
                date_col = date_cols[0]
                date_range['start'] = str(df[date_col].iloc[0])
                date_range['end'] = str(df[date_col].iloc[-1])
            except:
                pass
        
        info = {
            'n_samples': len(data),
            'n_features': len(feature_cols),
            'feature_names': feature_cols,
            'domain': domain,
            'date_range': date_range
        }
        
        return data, info
    
    def _detect_domain(self, filepath, feature_cols):
        """根据文件路径和特征名检测领域"""
        filepath_lower = filepath.lower()
        for domain in self.DOMAINS.keys():
            if domain.lower() in filepath_lower:
                return domain
        
        for domain, config in self.DOMAINS.items():
            domain_features = set(f.lower() for f in config['features'])
            file_features = set(f.lower() for f in feature_cols[:8])
            overlap = len(domain_features & file_features)
            if overlap >= 3:
                return domain
        
        return 'Unknown'
    
    def _fill_missing(self, data):
        """填充缺失值"""
        df = pd.DataFrame(data)
        df = df.ffill().bfill().fillna(0)
        return df.values
    
    def preprocess_for_vae(self, data, timesteps=50, scaler_type='standard'):
        """
        为 VAE 模型预处理数据
        
        Args:
            data: 原始数据 (n_samples, n_features)
            timesteps: 时间窗口大小
            scaler_type: 标准化类型 ('standard' 或 'minmax')
            
        Returns:
            预处理后的数据 (n_sequences, timesteps, n_features)
        """
        n_samples, n_features = data.shape
        
        if scaler_type == 'standard':
            scaler = StandardScaler()
        else:
            scaler = MinMaxScaler()
        
        data_scaled = scaler.fit_transform(data)
        self.scalers['main'] = scaler
        
        n_sequences = n_samples - timesteps + 1
        if n_sequences <= 0:
            raise ValueError(f"样本数({n_samples})小于时间窗口({timesteps})")
        
        sequences = np.zeros((n_sequences, timesteps, n_features))
        for i in range(n_sequences):
            sequences[i] = data_scaled[i:i+timesteps]
        
        return sequences
    
    def get_domain_statistics(self, data):
        """获取数据域统计信息"""
        stats = {
            'mean': np.mean(data, axis=0).tolist(),
            'std': np.std(data, axis=0).tolist(),
            'min': np.min(data, axis=0).tolist(),
            'max': np.max(data, axis=0).tolist(),
            'median': np.median(data, axis=0).tolist()
        }
        return stats
    
    def compare_domains(self, domains):
        """
        比较多个领域的数据特征
        
        Args:
            domains: 领域列表
            
        Returns:
            比较结果
        """
        results = {}
        for domain in domains:
            if domain not in self.DOMAINS:
                continue
            
            df = self.load_domain_data(domain)
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            data = df[numeric_cols].values
            
            results[domain] = {
                'n_samples': len(df),
                'n_features': len(numeric_cols),
                'statistics': self.get_domain_statistics(data),
                'anomaly_ratio': float(df['is_anomaly'].mean()) if 'is_anomaly' in df.columns else 0
            }
        
        return results


# 向后兼容
class TimeSeriesDataLoader(TimeMMDDataLoader):
    """向后兼容的旧类名"""
    pass
