"""
快速開始示範 (Quick Start Demo)
=============================

這個檔案展示如何使用機器學習模板的各種功能。
執行這個檔案就能看到完整的示範過程。

使用方法: python quick_start_demo.py
"""

import pandas as pd
import numpy as np
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
import warnings
warnings.filterwarnings('ignore')


def demo_basic_usage():
    """示範基本使用方法"""
    print("🎯 示範1: 基本使用方法 - 一鍵完成機器學習")
    print("=" * 60)

    # 載入經典資料集
    from sklearn.datasets import load_iris
    iris = load_iris()
    data = pd.DataFrame(iris.data, columns=iris.feature_names)
    data['species'] = iris.target

    print(f"載入鳶尾花資料集: {data.shape}")
    print("前5行資料:")
    print(data.head())

    # 一行完成整個機器學習流程
    try:
        from workflow import quick_ml_pipeline
        print(f"\n執行一鍵機器學習管線...")
        results = quick_ml_pipeline(data, 'species', 'Iris_Demo')

        if results['success']:
            best_acc = results['results']['training']['best_accuracy']
            print(f"🎉 成功！最佳準確率: {best_acc:.3f}")
        else:
            print(f"❌ 失敗: {results['error']}")

    except ImportError as e:
        print(f"❌ 模組載入失敗: {e}")
        print("請確認你在正確的目錄下執行此檔案")

    print("\n" + "="*60 + "\n")


def demo_step_by_step():
    """示範逐步執行"""
    print("🔧 示範2: 逐步執行 - 詳細控制每個階段")
    print("=" * 60)

    # 載入酒類資料集
    wine = load_wine()
    data = pd.DataFrame(wine.data, columns=wine.feature_names)
    data['wine_type'] = wine.target

    print(f"載入酒類資料集: {data.shape}")

    try:
        from workflow import MLWorkflow

        # 創建工作流程
        workflow = MLWorkflow(data, 'wine_type', 'Wine_Demo')

        # 逐步執行
        print("\n步驟1: 資料探索...")
        exploration = workflow.step1_data_exploration()
        print(f"   資料品質等級: {exploration['quality_report']['quality_grade']}")
        print(f"   數值特徵: {len(exploration['numeric_columns'])} 個")
        print(f"   類別特徵: {len(exploration['categorical_columns'])} 個")

        print("\n步驟2: 預處理...")
        preprocessing = workflow.step2_preprocessing()
        print(f"   最終特徵數: {preprocessing['final_feature_count']}")

        print("\n步驟3: 模型訓練...")
        training = workflow.step3_model_training(['logistic_ova', 'random_forest'])
        print(f"   最佳演算法: {training['best_algorithm']}")
        print(f"   最佳準確率: {training['best_accuracy']:.3f}")

        print("\n步驟4: 模型評估...")
        evaluation = workflow.step4_evaluation(generate_report=False)  # 不顯示圖表
        performance = evaluation['best_model_performance']
        print(f"   準確率: {performance['accuracy']:.3f}")
        print(f"   F1-Score: {performance['f1_macro']:.3f}")

    except ImportError as e:
        print(f"❌ 模組載入失敗: {e}")

    print("\n" + "="*60 + "\n")


def demo_individual_tools():
    """示範單獨工具使用"""
    print("🛠️ 示範3: 單獨工具使用 - 精細控制")
    print("=" * 60)

    # 載入乳癌資料集
    cancer = load_breast_cancer()
    data = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    data['diagnosis'] = cancer.target

    print(f"載入乳癌診斷資料集: {data.shape}")

    try:
        # 1. 資料檢查
        from quick_check import quick_data_check, data_quality_report
        print("\n🔍 使用資料檢查工具:")
        numeric_cols, categorical_cols = quick_data_check(data, show_plots=False)

        quality_report = data_quality_report(data, 'diagnosis')
        print(f"   資料品質評分: {quality_report['quality_score']}/100")

        # 2. 預處理
        from preprocessing import auto_preprocess
        print("\n🔧 使用預處理工具:")
        X, y, preprocessors = auto_preprocess(data, 'diagnosis')
        print(f"   處理後特徵形狀: {X.shape}")

        # 3. 模型訓練
        from model_training import auto_train_classify
        print("\n🤖 使用模型訓練工具:")
        training_results = auto_train_classify(X, y, algorithms=['logistic_ova', 'random_forest'])
        print(f"   最佳模型: {training_results['best_algorithm']}")

        # 4. 評估
        from evaluation import evaluate_model
        print("\n📈 使用評估工具:")
        evaluation = evaluate_model(
            training_results['best_model'],
            training_results['X_test'],
            training_results['y_test'],
            detailed=False
        )
        print(f"   最終準確率: {evaluation['accuracy']:.3f}")

    except ImportError as e:
        print(f"❌ 模組載入失敗: {e}")

    print("\n" + "="*60 + "\n")


def demo_custom_algorithms():
    """示範自定義演算法選擇"""
    print("⚙️ 示範4: 自定義演算法選擇")
    print("=" * 60)

    # 創建簡單測試資料
    np.random.seed(42)
    n_samples = 300
    n_features = 4
    n_classes = 3

    X = np.random.randn(n_samples, n_features)
    y = np.random.randint(0, n_classes, n_samples)

    data = pd.DataFrame(X, columns=[f'feature_{i}' for i in range(n_features)])
    data['target'] = y

    print(f"創建測試資料: {data.shape}")

    try:
        from workflow import quick_ml_pipeline

        # 測試不同演算法組合
        algorithm_sets = [
            ['logistic_ova'],
            ['logistic_ova', 'logistic_ovo'],
            ['logistic_ova', 'random_forest'],
            ['logistic_ova', 'logistic_ovo', 'random_forest']
        ]

        print("\n🔬 比較不同演算法組合:")
        for i, algorithms in enumerate(algorithm_sets, 1):
            print(f"\n組合 {i}: {algorithms}")
            results = quick_ml_pipeline(
                data, 'target', f'Test_{i}',
                algorithms=algorithms
            )

            if results['success']:
                best_algo = results['results']['training']['best_algorithm']
                best_acc = results['results']['training']['best_accuracy']
                print(f"   最佳: {best_algo} (準確率: {best_acc:.3f})")
            else:
                print(f"   失敗: {results['error']}")

    except ImportError as e:
        print(f"❌ 模組載入失敗: {e}")

    print("\n" + "="*60 + "\n")


def demo_project_template():
    """示範專案範本創建"""
    print("📁 示範5: 專案範本創建")
    print("=" * 60)

    try:
        from workflow import create_ml_project_template

        # 創建測試專案
        print("創建機器學習專案範本...")
        project_dir = create_ml_project_template("Demo_Project", ".")

        print(f"✅ 專案已創建於: {project_dir}")
        print("你現在可以:")
        print("1. 將資料放入 Demo_Project/data/ 目錄")
        print("2. 打開 Demo_Project/notebooks/Demo_Project_analysis.ipynb")
        print("3. 開始你的機器學習專案！")

    except ImportError as e:
        print(f"❌ 模組載入失敗: {e}")

    print("\n" + "="*60 + "\n")


def main():
    """主函數 - 執行所有示範"""
    print("🚀 機器學習萬能模板 - 快速開始示範")
    print("這個示範將展示模板的各種使用方法")
    print("="*60)

    # 檢查是否在正確目錄
    import os
    if not os.path.exists('quick_check.py'):
        print("❌ 錯誤：請在 my_ml_templates 目錄下執行此檔案")
        print("正確位置：/path/to/my_ml_templates/quick_start_demo.py")
        return

    try:
        # 示範1：基本使用
        demo_basic_usage()

        # 示範2：逐步執行
        demo_step_by_step()

        # 示範3：單獨工具
        demo_individual_tools()

        # 示範4：自定義演算法
        demo_custom_algorithms()

        # 示範5：專案範本
        demo_project_template()

        print("🎉 所有示範完成！")
        print("\n💡 接下來你可以:")
        print("1. 準備你自己的資料集")
        print("2. 使用 quick_ml_pipeline(data, 'target_column') 開始")
        print("3. 查看 README.md 了解更多功能")
        print("4. 根據需要使用單獨的工具模組")

    except KeyboardInterrupt:
        print("\n⏸️ 示範被中斷")
    except Exception as e:
        print(f"\n❌ 示範過程中出錯: {str(e)}")
        print("請檢查是否所有依賴都已安裝")


if __name__ == "__main__":
    main()