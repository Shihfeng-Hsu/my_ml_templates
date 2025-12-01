"""
模型訓練工具 (Model Training Tools)
=================================================

這個模組提供標準化的模型訓練和選擇函數。
使用方法:
    from model_training import auto_train_classify, compare_algorithms
    results = auto_train_classify(X, y)
"""

import pandas as pd
import numpy as np
import time
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


def choose_algorithm(problem_type='multiclass', num_classes=None, data_size=None, time_budget='medium'):
    """
    根據問題特性推薦合適的演算法

    參數:
        problem_type (str): 問題類型 ('binary', 'multiclass', 'regression')
        num_classes (int): 類別數量
        data_size (int): 資料量大小
        time_budget (str): 時間預算 ('fast', 'medium', 'slow')

    回傳:
        dict: 演算法推薦和原因
    """
    recommendations = {}

    if problem_type == 'multiclass':
        if time_budget == 'fast' or (data_size and data_size < 5000):
            recommendations = {
                "首選": {
                    "algorithm": "LogisticRegression",
                    "params": {"multi_class": "ovr", "max_iter": 1000},
                    "reason": "快速、簡單、可解釋性強",
                    "strategy": "一對多 (OvA)"
                },
                "替代": {
                    "algorithm": "LogisticRegression",
                    "params": {"multi_class": "multinomial", "max_iter": 1000},
                    "reason": "直接多類別，可能更準確",
                    "strategy": "多項式邏輯迴歸"
                }
            }
        elif time_budget == 'medium':
            recommendations = {
                "首選": {
                    "algorithm": "RandomForestClassifier",
                    "params": {"n_estimators": 100, "random_state": 42},
                    "reason": "平衡了準確度和速度，無需太多預處理",
                    "strategy": "集成學習"
                },
                "替代": {
                    "algorithm": "LogisticRegression",
                    "params": {"multi_class": "ovr", "max_iter": 1000},
                    "reason": "作為基準模型",
                    "strategy": "一對多 (OvA)"
                }
            }
        else:  # slow budget
            recommendations = {
                "首選": {
                    "algorithm": "SVC",
                    "params": {"kernel": "rbf", "probability": True},
                    "reason": "高準確度，適合複雜問題",
                    "strategy": "支援向量機"
                },
                "替代": {
                    "algorithm": "RandomForestClassifier",
                    "params": {"n_estimators": 200, "random_state": 42},
                    "reason": "更多樹提高準確度",
                    "strategy": "集成學習"
                }
            }

    return recommendations


def auto_train_classify(X, y, test_size=0.2, random_state=42, algorithms=['logistic_ova', 'logistic_ovo', 'random_forest'], cv_folds=5):
    """
    自動訓練多種分類演算法並比較結果

    參數:
        X (pd.DataFrame): 特徵資料
        y (pd.Series): 目標變數
        test_size (float): 測試集比例
        random_state (int): 隨機種子
        algorithms (list): 要比較的演算法列表
        cv_folds (int): 交叉驗證折數

    回傳:
        dict: 訓練結果和模型比較
    """
    print("🚀 開始自動模型訓練...")
    print(f"   資料形狀: {X.shape}")
    print(f"   類別數: {y.nunique()}")
    print(f"   演算法: {algorithms}")

    # 分割資料
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state,
        stratify=y if y.nunique() > 1 else None
    )

    print(f"✅ 資料分割: 訓練集 {X_train.shape[0]}，測試集 {X_test.shape[0]}")

    results = {}
    models = {}

    for algo in algorithms:
        print(f"\n🔧 訓練 {algo}...")
        start_time = time.time()

        # 選擇演算法和參數
        if algo == 'logistic_ova':
            model = LogisticRegression(multi_class='ovr', max_iter=1000, random_state=random_state)
            algo_name = "邏輯迴歸 (一對多)"
        elif algo == 'logistic_ovo':
            model = OneVsOneClassifier(LogisticRegression(max_iter=1000, random_state=random_state))
            algo_name = "邏輯迴歸 (一對一)"
        elif algo == 'logistic_multinomial':
            model = LogisticRegression(multi_class='multinomial', max_iter=1000, random_state=random_state)
            algo_name = "多項式邏輯迴歸"
        elif algo == 'random_forest':
            model = RandomForestClassifier(n_estimators=100, random_state=random_state)
            algo_name = "隨機森林"
        elif algo == 'svm':
            model = SVC(probability=True, random_state=random_state)
            algo_name = "支援向量機"
        else:
            continue

        # 訓練模型
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        training_time = time.time() - start_time

        # 計算指標
        accuracy = accuracy_score(y_test, y_pred)

        # 交叉驗證
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring='accuracy')

        results[algo] = {
            'model': model,
            'algorithm_name': algo_name,
            'accuracy': accuracy,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'training_time': training_time,
            'predictions': y_pred,
            'test_labels': y_test
        }

        models[algo] = model

        print(f"   ✅ 完成！準確率: {accuracy:.3f}")
        print(f"   交叉驗證: {cv_scores.mean():.3f} (±{cv_scores.std():.3f})")
        print(f"   訓練時間: {training_time:.2f} 秒")

    # 選擇最佳模型
    best_algo = max(results.keys(), key=lambda x: results[x]['accuracy'])
    best_result = results[best_algo]

    print(f"\n🏆 最佳模型: {best_result['algorithm_name']}")
    print(f"   測試準確率: {best_result['accuracy']:.3f}")
    print(f"   交叉驗證: {best_result['cv_mean']:.3f} (±{best_result['cv_std']:.3f})")

    # 詳細報告
    print(f"\n📊 最佳模型詳細報告:")
    print(classification_report(best_result['test_labels'], best_result['predictions']))

    return {
        'results': results,
        'models': models,
        'best_algorithm': best_algo,
        'best_model': best_result['model'],
        'best_accuracy': best_result['accuracy'],
        'X_test': X_test,
        'y_test': y_test
    }


def compare_algorithms_detailed(X, y, algorithms=None):
    """
    詳細比較多種演算法的性能

    參數:
        X (pd.DataFrame): 特徵資料
        y (pd.Series): 目標變數
        algorithms (list): 演算法配置列表

    回傳:
        pd.DataFrame: 比較結果表格
    """
    if algorithms is None:
        algorithms = [
            ('邏輯迴歸(OvA)', LogisticRegression(multi_class='ovr', max_iter=1000)),
            ('邏輯迴歸(OvO)', OneVsOneClassifier(LogisticRegression(max_iter=1000))),
            ('隨機森林', RandomForestClassifier(n_estimators=100, random_state=42)),
            ('支援向量機', SVC(probability=True, random_state=42))
        ]

    results = []

    print("🔄 詳細演算法比較中...")

    for name, model in algorithms:
        print(f"   正在評估 {name}...")

        start_time = time.time()

        # 交叉驗證
        cv_scores = cross_val_score(model, X, y, cv=5, scoring='accuracy')

        # 訓練時間測試
        model.fit(X, y)
        training_time = time.time() - start_time

        # 記錄結果
        results.append({
            '演算法': name,
            '平均準確率': cv_scores.mean(),
            '準確率標準差': cv_scores.std(),
            '最佳準確率': cv_scores.max(),
            '最差準確率': cv_scores.min(),
            '訓練時間(秒)': training_time,
            '穩定性評分': 1 - cv_scores.std()  # 標準差越小越穩定
        })

    # 轉換為DataFrame並排序
    comparison_df = pd.DataFrame(results)
    comparison_df = comparison_df.sort_values('平均準確率', ascending=False)

    print("✅ 比較完成！")
    print("\n📊 演算法比較結果:")
    print(comparison_df.round(3))

    return comparison_df


def hyperparameter_tuning(model_type, X, y, param_grid=None, cv=5):
    """
    自動超參數調整

    參數:
        model_type (str): 模型類型
        X (pd.DataFrame): 特徵資料
        y (pd.Series): 目標變數
        param_grid (dict): 參數網格 (可選)
        cv (int): 交叉驗證折數

    回傳:
        dict: 最佳模型和參數
    """
    print(f"🎛️ 開始 {model_type} 超參數調整...")

    if model_type == 'logistic':
        model = LogisticRegression(max_iter=1000, random_state=42)
        if param_grid is None:
            param_grid = {
                'multi_class': ['ovr', 'multinomial'],
                'C': [0.1, 1.0, 10.0],
                'solver': ['liblinear', 'lbfgs']
            }
    elif model_type == 'random_forest':
        model = RandomForestClassifier(random_state=42)
        if param_grid is None:
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [None, 10, 20],
                'min_samples_split': [2, 5, 10]
            }
    elif model_type == 'svm':
        model = SVC(random_state=42)
        if param_grid is None:
            param_grid = {
                'C': [0.1, 1, 10],
                'kernel': ['rbf', 'poly'],
                'gamma': ['scale', 'auto']
            }
    else:
        raise ValueError(f"不支援的模型類型: {model_type}")

    # 網格搜尋
    grid_search = GridSearchCV(
        model, param_grid, cv=cv, scoring='accuracy',
        n_jobs=-1, verbose=1
    )

    print("   執行網格搜尋...")
    grid_search.fit(X, y)

    print(f"✅ 最佳參數: {grid_search.best_params_}")
    print(f"✅ 最佳分數: {grid_search.best_score_:.3f}")

    return {
        'best_model': grid_search.best_estimator_,
        'best_params': grid_search.best_params_,
        'best_score': grid_search.best_score_,
        'cv_results': grid_search.cv_results_
    }


def plot_model_comparison(results, save_path=None):
    """
    視覺化模型比較結果

    參數:
        results (dict): auto_train_classify 的結果
        save_path (str): 儲存路徑 (可選)
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1. 準確率比較
    algorithms = list(results['results'].keys())
    accuracies = [results['results'][algo]['accuracy'] for algo in algorithms]
    algorithm_names = [results['results'][algo]['algorithm_name'] for algo in algorithms]

    axes[0, 0].bar(algorithm_names, accuracies, color='skyblue', alpha=0.7)
    axes[0, 0].set_title('測試集準確率比較')
    axes[0, 0].set_ylabel('準確率')
    axes[0, 0].tick_params(axis='x', rotation=45)

    # 在長條上顯示數值
    for i, acc in enumerate(accuracies):
        axes[0, 0].text(i, acc + 0.01, f'{acc:.3f}', ha='center', va='bottom')

    # 2. 交叉驗證分數比較
    cv_means = [results['results'][algo]['cv_mean'] for algo in algorithms]
    cv_stds = [results['results'][algo]['cv_std'] for algo in algorithms]

    axes[0, 1].bar(algorithm_names, cv_means, yerr=cv_stds,
                   color='lightgreen', alpha=0.7, capsize=5)
    axes[0, 1].set_title('交叉驗證準確率比較')
    axes[0, 1].set_ylabel('準確率')
    axes[0, 1].tick_params(axis='x', rotation=45)

    # 3. 訓練時間比較
    training_times = [results['results'][algo]['training_time'] for algo in algorithms]

    axes[1, 0].bar(algorithm_names, training_times, color='orange', alpha=0.7)
    axes[1, 0].set_title('訓練時間比較')
    axes[1, 0].set_ylabel('時間 (秒)')
    axes[1, 0].tick_params(axis='x', rotation=45)

    # 4. 混淆矩陣 (最佳模型)
    best_algo = results['best_algorithm']
    best_predictions = results['results'][best_algo]['predictions']
    best_test_labels = results['results'][best_algo]['test_labels']

    cm = confusion_matrix(best_test_labels, best_predictions)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, 1])
    axes[1, 1].set_title(f'混淆矩陣 - {results["results"][best_algo]["algorithm_name"]}')
    axes[1, 1].set_xlabel('預測標籤')
    axes[1, 1].set_ylabel('真實標籤')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"圖表已儲存至: {save_path}")

    plt.show()


def quick_predict(model, X_new, feature_names=None):
    """
    快速預測新資料

    參數:
        model: 訓練好的模型
        X_new: 新的特徵資料
        feature_names (list): 特徵名稱 (可選)

    回傳:
        dict: 預測結果和信心分數
    """
    predictions = model.predict(X_new)

    # 取得機率分數 (如果模型支援)
    try:
        probabilities = model.predict_proba(X_new)
        confidence = probabilities.max(axis=1)
    except:
        probabilities = None
        confidence = None

    results = {
        'predictions': predictions,
        'probabilities': probabilities,
        'confidence': confidence
    }

    # 格式化輸出
    print("🔮 預測結果:")
    for i, pred in enumerate(predictions):
        conf_str = f" (信心度: {confidence[i]:.3f})" if confidence is not None else ""
        print(f"   樣本 {i+1}: 類別 {pred}{conf_str}")

    return results


def save_model(model, file_path, metadata=None):
    """
    儲存訓練好的模型

    參數:
        model: 要儲存的模型
        file_path (str): 檔案路徑
        metadata (dict): 額外的元資料
    """
    import joblib

    model_data = {
        'model': model,
        'metadata': metadata or {},
        'saved_at': pd.Timestamp.now()
    }

    joblib.dump(model_data, file_path)
    print(f"✅ 模型已儲存至: {file_path}")


def load_model(file_path):
    """
    載入儲存的模型

    參數:
        file_path (str): 檔案路徑

    回傳:
        dict: 模型和元資料
    """
    import joblib

    model_data = joblib.load(file_path)
    print(f"✅ 模型已載入: {file_path}")
    print(f"   儲存時間: {model_data['saved_at']}")

    return model_data


if __name__ == "__main__":
    # 測試範例
    print("模型訓練工具測試")

    from sklearn.datasets import load_iris, load_wine

    # 載入資料
    data = load_iris()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)

    print("測試資料:")
    print(f"特徵形狀: {X.shape}")
    print(f"類別數: {y.nunique()}")

    # 自動訓練比較
    results = auto_train_classify(X, y, algorithms=['logistic_ova', 'logistic_ovo', 'random_forest'])

    # 視覺化比較
    plot_model_comparison(results)

    # 超參數調整
    tuning_result = hyperparameter_tuning('logistic', X, y)

    print("測試完成！")