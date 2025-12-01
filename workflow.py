"""
完整機器學習工作流程 (Complete ML Workflow)
=================================================

這個模組整合所有機器學習步驟為一個完整的工作流程。
使用方法:
    from workflow import MLWorkflow, quick_ml_pipeline
    workflow = MLWorkflow(data, target_column)
    results = workflow.run_complete_pipeline()
"""

import pandas as pd
import numpy as np
import time
from pathlib import Path

# 導入自定義模組
from quick_check import quick_data_check, check_target_balance, data_quality_report
from preprocessing import decide_preprocessing, auto_preprocess
from model_training import auto_train_classify, compare_algorithms_detailed
from evaluation import evaluate_model, plot_evaluation_report, compare_models_evaluation


class MLWorkflow:
    """
    完整的機器學習工作流程類別
    """

    def __init__(self, data, target_column, project_name="ML_Project"):
        """
        初始化機器學習工作流程

        參數:
            data (pd.DataFrame): 資料集
            target_column (str): 目標變數欄位名稱
            project_name (str): 專案名稱
        """
        self.data = data.copy()
        self.target_column = target_column
        self.project_name = project_name
        self.results = {}

        # 工作流程狀態
        self.stages_completed = {
            'data_exploration': False,
            'preprocessing': False,
            'model_training': False,
            'evaluation': False
        }

        print(f"🚀 初始化機器學習工作流程: {project_name}")
        print(f"   資料形狀: {data.shape}")
        print(f"   目標變數: {target_column}")

    def step1_data_exploration(self):
        """步驟1：資料探索"""
        print("\n" + "="*60)
        print("📊 步驟 1: 資料探索和品質檢查")
        print("="*60)

        # 快速資料檢查
        numeric_cols, categorical_cols = quick_data_check(self.data)

        # 目標變數分析
        if self.target_column in self.data.columns:
            target_info = check_target_balance(self.data, self.target_column)
        else:
            raise ValueError(f"目標變數 '{self.target_column}' 不在資料集中")

        # 完整品質報告
        quality_report = data_quality_report(self.data, self.target_column)

        # 儲存結果
        self.results['exploration'] = {
            'numeric_columns': numeric_cols,
            'categorical_columns': categorical_cols,
            'target_info': target_info,
            'quality_report': quality_report,
            'data_shape': self.data.shape,
            'missing_values': self.data.isnull().sum().sum()
        }

        self.stages_completed['data_exploration'] = True
        print("✅ 資料探索完成")

        return self.results['exploration']

    def step2_preprocessing(self):
        """步驟2：資料預處理"""
        if not self.stages_completed['data_exploration']:
            print("⚠️ 請先完成資料探索步驟")
            return None

        print("\n" + "="*60)
        print("🔧 步驟 2: 資料預處理")
        print("="*60)

        exploration_results = self.results['exploration']

        # 制定預處理策略
        preprocessing_plan = decide_preprocessing(
            exploration_results['numeric_columns'],
            exploration_results['categorical_columns'],
            self.target_column,
            self.data
        )

        # 執行自動預處理
        X, y, preprocessors = auto_preprocess(
            self.data,
            self.target_column,
            exploration_results['numeric_columns'],
            exploration_results['categorical_columns']
        )

        # 儲存結果
        self.results['preprocessing'] = {
            'X': X,
            'y': y,
            'preprocessors': preprocessors,
            'preprocessing_plan': preprocessing_plan,
            'final_feature_count': X.shape[1],
            'feature_names': X.columns.tolist()
        }

        self.stages_completed['preprocessing'] = True
        print("✅ 資料預處理完成")

        return self.results['preprocessing']

    def step3_model_training(self, algorithms=None, cv_folds=5):
        """步驟3：模型訓練"""
        if not self.stages_completed['preprocessing']:
            print("⚠️ 請先完成資料預處理步驟")
            return None

        print("\n" + "="*60)
        print("🤖 步驟 3: 模型訓練和比較")
        print("="*60)

        X = self.results['preprocessing']['X']
        y = self.results['preprocessing']['y']

        # 預設演算法列表
        if algorithms is None:
            algorithms = ['logistic_ova', 'logistic_ovo', 'random_forest']

        # 自動訓練比較多種演算法
        training_results = auto_train_classify(
            X, y,
            algorithms=algorithms,
            cv_folds=cv_folds
        )

        # 詳細演算法比較
        comparison_results = compare_algorithms_detailed(X, y)

        # 儲存結果
        self.results['training'] = {
            'training_results': training_results,
            'comparison_results': comparison_results,
            'best_model': training_results['best_model'],
            'best_algorithm': training_results['best_algorithm'],
            'best_accuracy': training_results['best_accuracy']
        }

        self.stages_completed['model_training'] = True
        print("✅ 模型訓練完成")

        return self.results['training']

    def step4_evaluation(self, generate_report=True):
        """步驟4：模型評估"""
        if not self.stages_completed['model_training']:
            print("⚠️ 請先完成模型訓練步驟")
            return None

        print("\n" + "="*60)
        print("📈 步驟 4: 模型評估和分析")
        print("="*60)

        training_results = self.results['training']['training_results']
        best_model = self.results['training']['best_model']

        # 獲取測試資料
        X_test = training_results['X_test']
        y_test = training_results['y_test']

        # 獲取類別名稱
        target_info = self.results['exploration']['target_info']
        if 'unique_values' in target_info and target_info['unique_values'] is not None:
            class_names = [str(val) for val in target_info['unique_values']]
        else:
            unique_labels = sorted(y_test.unique())
            class_names = [f"類別{i}" for i in unique_labels]

        # 評估最佳模型
        evaluation_results = evaluate_model(
            best_model, X_test, y_test, class_names
        )

        # 比較所有訓練的模型
        models_dict = {
            results['algorithm_name']: results['model']
            for algo, results in training_results['results'].items()
        }

        model_comparison = compare_models_evaluation(
            models_dict, X_test, y_test, class_names
        )

        # 視覺化評估報告
        if generate_report:
            plot_evaluation_report(evaluation_results, class_names)

        # 儲存結果
        self.results['evaluation'] = {
            'evaluation_results': evaluation_results,
            'model_comparison': model_comparison,
            'class_names': class_names,
            'best_model_performance': {
                'accuracy': evaluation_results['accuracy'],
                'f1_macro': evaluation_results['f1_macro'],
                'precision_macro': evaluation_results['precision_macro'],
                'recall_macro': evaluation_results['recall_macro']
            }
        }

        self.stages_completed['evaluation'] = True
        print("✅ 模型評估完成")

        return self.results['evaluation']

    def run_complete_pipeline(self, algorithms=None, generate_reports=True):
        """執行完整的機器學習管線"""
        print(f"🔥 開始執行完整機器學習管線: {self.project_name}")
        start_time = time.time()

        try:
            # 步驟1：資料探索
            self.step1_data_exploration()

            # 步驟2：資料預處理
            self.step2_preprocessing()

            # 步驟3：模型訓練
            self.step3_model_training(algorithms)

            # 步驟4：模型評估
            self.step4_evaluation(generate_reports)

            total_time = time.time() - start_time

            # 生成完整摘要
            self._generate_pipeline_summary(total_time)

            print(f"\n🎉 完整管線執行成功！總耗時: {total_time:.2f} 秒")

            return {
                'success': True,
                'results': self.results,
                'best_model': self.results['training']['best_model'],
                'execution_time': total_time
            }

        except Exception as e:
            print(f"\n❌ 管線執行失敗: {str(e)}")
            return {
                'success': False,
                'error': str(e),
                'results': self.results
            }

    def _generate_pipeline_summary(self, execution_time):
        """生成管線執行摘要"""
        print(f"\n📋 機器學習管線執行摘要")
        print("=" * 60)

        # 資料摘要
        exploration = self.results['exploration']
        print(f"📊 資料摘要:")
        print(f"   原始資料: {exploration['data_shape'][0]:,} 樣本, {exploration['data_shape'][1]} 特徵")
        print(f"   資料品質: {exploration['quality_report']['quality_grade']}")
        print(f"   目標變數平衡: {exploration['target_info']['status']}")

        # 預處理摘要
        preprocessing = self.results['preprocessing']
        print(f"\n🔧 預處理摘要:")
        print(f"   最終特徵數: {preprocessing['final_feature_count']}")
        print(f"   特徵縮放: 已完成")
        print(f"   類別編碼: 已完成")

        # 訓練摘要
        training = self.results['training']
        print(f"\n🤖 模型訓練摘要:")
        print(f"   最佳演算法: {training['best_algorithm']}")
        print(f"   最佳準確率: {training['best_accuracy']:.3f}")

        # 評估摘要
        evaluation = self.results['evaluation']
        performance = evaluation['best_model_performance']
        print(f"\n📈 最終效能:")
        print(f"   準確率: {performance['accuracy']:.3f}")
        print(f"   F1-Score: {performance['f1_macro']:.3f}")
        print(f"   精確度: {performance['precision_macro']:.3f}")
        print(f"   召回率: {performance['recall_macro']:.3f}")

        print(f"\n⏱️ 總執行時間: {execution_time:.2f} 秒")

    def save_results(self, output_dir=None):
        """儲存結果到檔案"""
        if output_dir is None:
            output_dir = Path(f"./results_{self.project_name}")

        output_dir = Path(output_dir)
        output_dir.mkdir(exist_ok=True)

        print(f"💾 儲存結果到 {output_dir}")

        # 儲存最佳模型
        if 'training' in self.results:
            import joblib
            model_path = output_dir / "best_model.pkl"
            joblib.dump(self.results['training']['best_model'], model_path)
            print(f"   ✅ 模型已儲存: {model_path}")

        # 儲存預處理器
        if 'preprocessing' in self.results:
            preprocessor_path = output_dir / "preprocessors.pkl"
            joblib.dump(self.results['preprocessing']['preprocessors'], preprocessor_path)
            print(f"   ✅ 預處理器已儲存: {preprocessor_path}")

        # 儲存評估結果
        if 'evaluation' in self.results:
            comparison_path = output_dir / "model_comparison.csv"
            self.results['evaluation']['model_comparison'].to_csv(comparison_path)
            print(f"   ✅ 模型比較表已儲存: {comparison_path}")

        # 儲存完整結果
        results_path = output_dir / "complete_results.pkl"
        import pickle
        with open(results_path, 'wb') as f:
            pickle.dump(self.results, f)
        print(f"   ✅ 完整結果已儲存: {results_path}")

        return str(output_dir)


def quick_ml_pipeline(data, target_column, project_name="QuickML", algorithms=None):
    """
    快速機器學習管線 - 一鍵執行所有步驟

    參數:
        data (pd.DataFrame): 資料集
        target_column (str): 目標變數欄位名稱
        project_name (str): 專案名稱
        algorithms (list): 要嘗試的演算法列表

    回傳:
        dict: 完整結果
    """
    print("⚡ 快速機器學習管線")
    print("   適用於快速原型開發和基準測試")

    # 創建工作流程實例
    workflow = MLWorkflow(data, target_column, project_name)

    # 執行完整管線
    results = workflow.run_complete_pipeline(algorithms)

    # 自動儲存結果
    if results['success']:
        output_dir = workflow.save_results()
        results['output_directory'] = output_dir

    return results


def load_and_run_pipeline(data_path, target_column, **kwargs):
    """
    載入資料並執行管線

    參數:
        data_path (str): 資料檔案路徑
        target_column (str): 目標變數欄位名稱
        **kwargs: 其他參數傳遞給 quick_ml_pipeline

    回傳:
        dict: 完整結果
    """
    print(f"📁 載入資料: {data_path}")

    # 根據檔案副檔名載入資料
    if data_path.endswith('.csv'):
        data = pd.read_csv(data_path)
    elif data_path.endswith(('.xlsx', '.xls')):
        data = pd.read_excel(data_path)
    elif data_path.endswith('.json'):
        data = pd.read_json(data_path)
    else:
        raise ValueError(f"不支援的檔案格式: {data_path}")

    print(f"✅ 資料載入成功: {data.shape}")

    # 執行管線
    return quick_ml_pipeline(data, target_column, **kwargs)


def create_ml_project_template(project_name, base_dir="."):
    """
    創建機器學習專案範本

    參數:
        project_name (str): 專案名稱
        base_dir (str): 基礎目錄
    """
    project_dir = Path(base_dir) / project_name
    project_dir.mkdir(exist_ok=True)

    # 創建目錄結構
    directories = [
        'data',
        'notebooks',
        'src',
        'models',
        'results',
        'reports'
    ]

    for directory in directories:
        (project_dir / directory).mkdir(exist_ok=True)

    # 創建範本檔案
    template_notebook = f"""{{
 "cells": [
  {{
   "cell_type": "markdown",
   "metadata": {{}},
   "source": [
    "# {project_name} 機器學習專案\\n",
    "\\n",
    "此筆記本使用我們的機器學習模板進行快速開發。"
   ]
  }},
  {{
   "cell_type": "code",
   "execution_count": null,
   "metadata": {{}},
   "outputs": [],
   "source": [
    "# 導入機器學習模板\\n",
    "import sys\\n",
    "sys.path.append('../path/to/ml_templates')\\n",
    "\\n",
    "from workflow import quick_ml_pipeline\\n",
    "import pandas as pd"
   ]
  }},
  {{
   "cell_type": "code",
   "execution_count": null,
   "metadata": {{}},
   "outputs": [],
   "source": [
    "# 載入資料\\n",
    "data = pd.read_csv('../data/your_data.csv')\\n",
    "\\n",
    "# 執行快速機器學習管線\\n",
    "results = quick_ml_pipeline(data, 'target_column', '{project_name}')\\n",
    "\\n",
    "# 檢查結果\\n",
    "if results['success']:\\n",
    "    print('管線執行成功！')\\n",
    "    print(f'最佳模型準確率: {{results[\\"results\\"][\\"training\\"][\\"best_accuracy\\"]:.3f}}')\\n",
    "else:\\n",
    "    print(f'管線執行失敗: {{results[\\"error\\"]}}')\\n"
   ]
  }}
 ],
 "metadata": {{
  "kernelspec": {{
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  }},
  "language_info": {{
   "name": "python",
   "version": "3.8.0"
  }}
 }},
 "nbformat": 4,
 "nbformat_minor": 4
}}"""

    notebook_path = project_dir / "notebooks" / f"{project_name}_analysis.ipynb"
    with open(notebook_path, 'w', encoding='utf-8') as f:
        f.write(template_notebook)

    # 創建 README
    readme_content = f"""# {project_name}

此專案使用標準機器學習模板進行開發。

## 目錄結構

- `data/`: 資料檔案
- `notebooks/`: Jupyter 筆記本
- `src/`: 原始碼
- `models/`: 訓練好的模型
- `results/`: 實驗結果
- `reports/`: 報告和文件

## 快速開始

1. 將資料放入 `data/` 目錄
2. 打開 `notebooks/{project_name}_analysis.ipynb`
3. 執行筆記本中的程式碼

## 使用機器學習模板

```python
from workflow import quick_ml_pipeline
results = quick_ml_pipeline(data, 'target_column')
```

"""

    readme_path = project_dir / "README.md"
    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write(readme_content)

    print(f"🎉 機器學習專案範本已創建: {project_dir}")
    print(f"   📁 目錄結構已設置")
    print(f"   📓 範本筆記本: {notebook_path}")
    print(f"   📄 README 檔案: {readme_path}")

    return str(project_dir)


if __name__ == "__main__":
    # 測試範例
    print("機器學習工作流程測試")

    # 使用 sklearn 內建資料集測試
    from sklearn.datasets import load_iris, load_wine
    import pandas as pd

    # 載入資料
    data = load_wine()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target

    print("測試資料:")
    print(df.head())

    # 執行快速管線
    results = quick_ml_pipeline(df, 'target', 'Wine_Classification')

    if results['success']:
        print(f"\n🎉 測試成功！")
        print(f"最佳準確率: {results['results']['training']['best_accuracy']:.3f}")
    else:
        print(f"❌ 測試失敗: {results['error']}")

    print("測試完成！")