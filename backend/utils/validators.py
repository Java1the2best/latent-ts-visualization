"""
数据加载与校验模块
提供 load_and_validate_csv() — 通用时序数据入口
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, List, Optional
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)


class DataValidationError(Exception):
    """数据校验异常 —— 携带中文说明，前端可直接展示"""


def load_and_validate_csv(file_path: str) -> Tuple[pd.DataFrame, Dict]:
    """
    通用时序数据加载与校验。

    1. 自动识别时间列（优先解析第一列 / 含 time|date 字样的列）。
       解析失败 → 允许不带时间列，仅按索引排序。
    2. 自动提取所有数值列为特征，剔除 is_anomaly / label 等标签列。
    3. 鲁棒性检查：NaN、方差为 0、行数 < 100。

    返回: (清洗后的 DataFrame, 元信息字典)
    失败: 抛出 DataValidationError（含中文说明）
    """
    # ===== 1. 文件读取 =====
    try:
        if file_path.endswith('.csv'):
            df = pd.read_csv(file_path)
        elif file_path.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(file_path)
        else:
            raise DataValidationError('不支持的文件格式，仅接受 .csv / .xlsx / .xls')
    except pd.errors.EmptyDataError:
        raise DataValidationError('文件为空，请检查文件内容')
    except pd.errors.ParserError:
        raise DataValidationError('CSV 文件格式损坏，无法解析。请检查文件编码是否为 UTF-8')
    except Exception as e:
        raise DataValidationError(f'文件读取失败：{str(e)}')

    # ===== 2. 自动识别时间列 =====
    time_cols = _detect_time_columns(df)
    if time_cols:
        try:
            df[time_cols[0]] = pd.to_datetime(df[time_cols[0]], errors='coerce')
            if df[time_cols[0]].notna().sum() > 0:
                df = df.sort_values(time_cols[0]).reset_index(drop=True)
                time_col_found = time_cols[0]
            else:
                time_col_found = None
        except Exception:
            time_col_found = None
    else:
        time_col_found = None

    if time_col_found is None:
        # 没有可用的时间列 → 按索引顺序
        df = df.reset_index(drop=True)

    # ===== 3. 提取数值特征列 =====
    label_keywords = ['is_anomaly', 'label', 'target', 'anomaly', 'flag', 'class', 'category']
    feature_cols = _extract_numeric_features(df, time_col_found, label_keywords)

    if len(feature_cols) == 0:
        raise DataValidationError('未检测到可用的数值列。请确保 CSV 中包含数值类型的时间序列数据（排除标签列后）')

    # ===== 4. NaN 处理 =====
    nan_counts = df[feature_cols].isna().sum()
    total_nan = nan_counts.sum()
    n_rows, _ = df.shape
    if total_nan > 0:
        # 整行全是 NaN 的特征列 → 剔除
        full_nan_cols = [c for c in feature_cols if nan_counts[c] == n_rows]
        if full_nan_cols:
            feature_cols = [c for c in feature_cols if c not in full_nan_cols]
        # 剩余 NaN → 前向/后向填充 → 填 0
        df[feature_cols] = df[feature_cols].fillna(method='ffill').fillna(method='bfill').fillna(0)

    if len(feature_cols) == 0:
        raise DataValidationError('所有数值列均为空值（全 NaN），无法进行训练')

    # ===== 5. 行数检查（必须在方差检查之前）=====
    if n_rows < 100:
        raise DataValidationError(
            f'数据行数不足（当前 {n_rows} 行），至少需要 100 行才能进行可靠的 LSTM 时序建模。'
            f'请扩充数据集后再试。'
        )

    # ===== 6. 零方差检查 =====
    zero_var_cols = [c for c in feature_cols if df[c].nunique() <= 1]
    if len(zero_var_cols) == len(feature_cols):
        raise DataValidationError('所有特征列的方差均为 0（每列数据完全相同），无法提取有意义的时序模式')
    if zero_var_cols:
        feature_cols = [c for c in feature_cols if c not in zero_var_cols]

    # ===== 7. 极端值检查 =====
    for col in feature_cols:
        col_max, col_min = df[col].max(), df[col].min()
        if np.isinf(col_max) or np.isinf(col_min):
            raise DataValidationError(f'列 "{col}" 包含无穷大值，请检查数据来源')
        if abs(col_max) > 1e15 or abs(col_min) > 1e15:
            raise DataValidationError(
                f'列 "{col}" 的值范围过大（{col_min:.2e} ~ {col_max:.2e}），可能导致数值溢出'
            )

    # ===== 元信息 =====
    meta = {
        'n_rows': n_rows,
        'n_features': len(feature_cols),
        'feature_names': feature_cols,
        'time_col': time_col_found,
        'time_col_found': time_col_found is not None,
        'zero_var_cols_removed': zero_var_cols,
        'total_cols_in_file': df.shape[1],
        'has_nan': total_nan > 0,
        'nan_count': int(total_nan),
    }

    return df, meta


# ─── 内部辅助 ──────────────────────────────────────────────

def _detect_time_columns(df: pd.DataFrame) -> List[str]:
    """自动识别时间列：第一列优先，其次匹配 time/date 关键字"""
    candidates = []
    cols = df.columns.tolist()

    # 规则 A：第一列尝试
    if cols:
        first = cols[0]
        first_lower = first.lower()
        if any(kw in first_lower for kw in ['time', 'date', 'timestamp', 'start', 'end', 'datetime']):
            candidates.append(first)

    # 规则 B：按列名关键字
    for col in cols:
        col_lower = col.lower()
        if col in candidates:
            continue
        if any(kw in col_lower for kw in ['time', 'date', 'timestamp', 'start', 'end', 'datetime']):
            candidates.append(col)

    # 规则 C：第一列无论名字都试试（兜底）
    if not candidates and cols:
        candidates.append(cols[0])

    return candidates


def _extract_numeric_features(
    df: pd.DataFrame,
    time_col: Optional[str],
    label_keywords: List[str],
) -> List[str]:
    """提取数值特征列，排除时间列和标签列"""
    exclude_cols = set()
    if time_col:
        exclude_cols.add(time_col)

    for col in df.columns:
        col_lower = col.lower()
        # 已知标签列
        if any(kw == col_lower or kw in col_lower for kw in label_keywords):
            exclude_cols.add(col)
        # 非数值型（object / category / bool）直接排除
        if df[col].dtype == 'object' or str(df[col].dtype) == 'category':
            # 除非能安全转换
            try:
                converted = pd.to_numeric(df[col], errors='coerce')
                if len(converted) > 0 and converted.notna().sum() / max(len(converted), 1) < 0.8:
                    exclude_cols.add(col)
                else:
                    df[col] = converted
            except Exception:
                exclude_cols.add(col)

    feature_cols = [c for c in df.columns if c not in exclude_cols]

    # 最终筛选：只保留数值型
    numeric_cols = []
    for c in feature_cols:
        if np.issubdtype(df[c].dtype, np.number):
            numeric_cols.append(c)
        else:
            try:
                df[c] = pd.to_numeric(df[c], errors='coerce')
                if df[c].notna().sum() > 0:
                    numeric_cols.append(c)
            except Exception:
                pass

    return numeric_cols
