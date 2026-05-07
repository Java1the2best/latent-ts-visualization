"""
数据校验模块 — 拦截脏数据，防止模型崩溃
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Optional


class ValidationError(Exception):
    """业务校验异常，携带中文错误信息"""
    pass


def validate_csv_schema(filepath: str) -> Tuple[pd.DataFrame, Dict]:
    """
    校验 CSV 文件的可训练性。
    返回 (清洗后的DataFrame, 元信息)，校验失败抛 ValidationError。
    """
    # 1. 文件读取
    try:
        if filepath.endswith('.csv'):
            df = pd.read_csv(filepath)
        elif filepath.endswith(('.xlsx', '.xls')):
            df = pd.read_excel(filepath)
        else:
            raise ValidationError(f'不支持的文件格式，仅接受 .csv / .xlsx / .xls')
    except pd.errors.EmptyDataError:
        raise ValidationError('文件为空，请检查文件内容')
    except pd.errors.ParserError:
        raise ValidationError('CSV 文件格式损坏，无法解析。请检查文件编码是否为 UTF-8')
    except Exception as e:
        raise ValidationError(f'文件读取失败: {str(e)}')

    # 2. 样本量检查
    n_rows, n_cols = df.shape
    if n_rows < 20:
        raise ValidationError(f'数据行数过少（{n_rows} 行），至少需要 20 行才能进行时序分析')
    if n_cols < 2:
        raise ValidationError(f'数据列数过少（{n_cols} 列），至少需要 2 列（含数值特征）')

    # 3. 识别数值列 (排除日期/标签类列)
    exclude_keywords = ['date', 'time', 'timestamp', 'label', 'target', 'anomaly', 'id']
    numeric_cols = []
    for col in df.columns:
        col_lower = col.lower()
        is_excluded = any(kw in col_lower for kw in exclude_keywords)
        if not is_excluded:
            try:
                # 强制转换为数值，不能转换的变 NaN
                converted = pd.to_numeric(df[col], errors='coerce')
                non_nan_ratio = converted.notna().sum() / len(converted)
                if non_nan_ratio > 0.8:  # 超过 80% 是数值，视为数值列
                    numeric_cols.append(col)
                    df[col] = converted
            except Exception:
                pass

    if len(numeric_cols) == 0:
        raise ValidationError('未检测到可用的数值列。请确保 CSV 中包含数值类型的时间序列数据')

    # 4. 填充剩余 NaN
    df[numeric_cols] = df[numeric_cols].fillna(method='ffill').fillna(method='bfill').fillna(0)

    # 5. 方差检查 — 全相同的列会导致 StandardScaler 产生 NaN
    zero_var_cols = []
    for col in numeric_cols:
        if df[col].nunique() <= 1:
            zero_var_cols.append(col)

    if len(zero_var_cols) == len(numeric_cols):
        raise ValidationError('所有数值列的方差均为 0（每列的数据都完全相同），无法进行有意义的模型训练')

    if zero_var_cols:
        # 自动移除零方差列，但仍保留提示
        numeric_cols = [c for c in numeric_cols if c not in zero_var_cols]

    # 6. 极端值检测 — 全零或全NaN列已被上面处理，此处检测异常大/小的范围
    for col in numeric_cols:
        col_max = df[col].max()
        col_min = df[col].min()
        if abs(col_max) > 1e15 or abs(col_min) > 1e15:
            raise ValidationError(f'列 "{col}" 的值范围过大（{col_min:.2e} ~ {col_max:.2e}），可能导致数值溢出')
        if np.isinf(col_max) or np.isinf(col_min):
            raise ValidationError(f'列 "{col}" 包含无穷大值，请检查数据来源')

    # 7. 检测列数一致性警告
    if n_cols > 200:
        raise ValidationError(f'数据列数过多（{n_cols} 列），当前系统针对中低维时序优化，建议筛选核心特征后再上传')

    meta = {
        'n_rows': n_rows,
        'n_cols': len(numeric_cols),
        'numeric_cols': numeric_cols,
        'zero_var_cols': zero_var_cols,
        'total_cols_in_file': n_cols
    }

    return df, meta


def validate_training_ready(filepath: str) -> dict:
    """
    快速检查：该文件能否用于训练？返回状态字典。
    不会抛异常，适合 API 返回。
    """
    try:
        df, meta = validate_csv_schema(filepath)
        return {
            'code': 200,
            'valid': True,
            'msg': f'数据校验通过：{meta["n_rows"]} 行 × {meta["n_cols"]} 个数值特征',
            'meta': meta,
            'preview_cols': meta['numeric_cols'][:8]
        }
    except ValidationError as e:
        return {
            'code': 400,
            'valid': False,
            'msg': str(e),
            'meta': None
        }
