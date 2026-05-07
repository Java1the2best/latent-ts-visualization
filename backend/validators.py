"""
向后兼容模块 —— 请使用 backend/utils/validators 中的新实现。
"""

import sys
import os

# 确保 backend 在 path 中
sys.path.insert(0, os.path.dirname(__file__))

from utils.validators import load_and_validate_csv, DataValidationError

# 保留旧接口别名
validate_csv_schema = load_and_validate_csv
ValidationError = DataValidationError
