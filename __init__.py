"""
機器學習萬能模板 (ML Universal Templates)
===========================================

這是一套完整的機器學習模板工具包，專為解決「知道每個步驟但不知道如何開始」的問題而設計。

快速使用：
    from my_ml_templates.workflow import quick_ml_pipeline
    results = quick_ml_pipeline(data, 'target_column')

模組說明：
    - quick_check: 資料探索和品質檢查
    - preprocessing: 資料預處理和決策
    - model_training: 模型訓練和比較
    - evaluation: 模型評估和視覺化
    - workflow: 完整工作流程整合
"""

__version__ = "1.0.0"
__author__ = "Claude"
__email__ = "noreply@anthropic.com"

# 導入主要功能
from .workflow import quick_ml_pipeline, MLWorkflow, load_and_run_pipeline
from .quick_check import quick_data_check, check_target_balance, data_quality_report
from .preprocessing import auto_preprocess, decide_preprocessing
from .model_training import auto_train_classify, choose_algorithm
from .evaluation import evaluate_model, plot_evaluation_report

# 版本資訊
VERSION_INFO = {
    'major': 1,
    'minor': 0,
    'patch': 0,
    'status': 'stable'
}

def get_version():
    """取得版本資訊"""
    return f"{VERSION_INFO['major']}.{VERSION_INFO['minor']}.{VERSION_INFO['patch']}"

def show_info():
    """顯示套件資訊"""
    print("🎯 機器學習萬能模板 (ML Universal Templates)")
    print(f"版本: {get_version()}")
    print("作者: Claude")
    print("\n快速開始:")
    print("from my_ml_templates import quick_ml_pipeline")
    print("results = quick_ml_pipeline(data, 'target_column')")
    print("\n詳細說明請參考 README.md")

# 設定可以被 import * 匯入的函數
__all__ = [
    # 主要工作流程
    'quick_ml_pipeline',
    'MLWorkflow',
    'load_and_run_pipeline',

    # 資料檢查
    'quick_data_check',
    'check_target_balance',
    'data_quality_report',

    # 預處理
    'auto_preprocess',
    'decide_preprocessing',

    # 模型訓練
    'auto_train_classify',
    'choose_algorithm',

    # 評估
    'evaluate_model',
    'plot_evaluation_report',

    # 工具函數
    'get_version',
    'show_info'
]