"""
模型評估工具 (Model Evaluation Tools)
=================================================

這個模組提供全面的模型評估和視覺化函數。
使用方法:
    from evaluation import evaluate_model, plot_evaluation_report
    report = evaluate_model(model, X_test, y_test)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc,
    roc_auc_score, precision_recall_curve, average_precision_score
)
from sklearn.model_selection import learning_curve, validation_curve
import warnings


def evaluate_model(model, X_test, y_test, class_names=None, detailed=True):
    """
    全面評估模型效能

    參數:
        model: 訓練好的模型
        X_test (pd.DataFrame): 測試特徵
        y_test (pd.Series): 測試標籤
        class_names (list): 類別名稱 (可選)
        detailed (bool): 是否顯示詳細報告

    回傳:
        dict: 評估結果
    """
    print("📊 開始模型評估...")

    # 預測
    y_pred = model.predict(X_test)

    # 基本指標
    accuracy = accuracy_score(y_test, y_pred)

    # 多類別分類指標
    precision_macro = precision_score(y_test, y_pred, average='macro', zero_division=0)
    recall_macro = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average='macro', zero_division=0)

    precision_micro = precision_score(y_test, y_pred, average='micro', zero_division=0)
    recall_micro = recall_score(y_test, y_pred, average='micro', zero_division=0)
    f1_micro = f1_score(y_test, y_pred, average='micro', zero_division=0)

    # 混淆矩陣
    cm = confusion_matrix(y_test, y_pred)

    # 分類報告
    report = classification_report(y_test, y_pred,
                                 target_names=class_names,
                                 output_dict=True,
                                 zero_division=0)

    # 機率預測 (如果支援)
    y_proba = None
    roc_auc = None
    try:
        y_proba = model.predict_proba(X_test)

        # 計算多類別 ROC AUC
        if len(np.unique(y_test)) > 2:  # 多類別
            try:
                roc_auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='macro')
            except:
                roc_auc = None
        else:  # 二元分類
            roc_auc = roc_auc_score(y_test, y_proba[:, 1])
    except:
        pass

    # 整理結果
    evaluation_results = {
        'predictions': y_pred,
        'probabilities': y_proba,
        'accuracy': accuracy,
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'precision_micro': precision_micro,
        'recall_micro': recall_micro,
        'f1_micro': f1_micro,
        'confusion_matrix': cm,
        'classification_report': report,
        'roc_auc': roc_auc
    }

    if detailed:
        print_evaluation_summary(evaluation_results, class_names)

    return evaluation_results


def print_evaluation_summary(results, class_names=None):
    """打印評估摘要"""
    print("\n🎯 評估結果摘要:")
    print("=" * 50)

    # 整體指標
    print(f"📈 整體指標:")
    print(f"   準確率 (Accuracy): {results['accuracy']:.3f}")
    print(f"   F1-Score (Macro): {results['f1_macro']:.3f}")
    print(f"   F1-Score (Micro): {results['f1_micro']:.3f}")

    if results['roc_auc'] is not None:
        print(f"   ROC AUC: {results['roc_auc']:.3f}")

    # 效能等級評估
    accuracy = results['accuracy']
    if accuracy >= 0.95:
        performance_level = "🌟 優秀 (Excellent)"
    elif accuracy >= 0.90:
        performance_level = "🎯 良好 (Good)"
    elif accuracy >= 0.80:
        performance_level = "👍 中等 (Fair)"
    elif accuracy >= 0.70:
        performance_level = "⚠️ 需改善 (Poor)"
    else:
        performance_level = "❌ 很差 (Very Poor)"

    print(f"\n🏆 模型效能等級: {performance_level}")

    # 類別別詳細指標
    print(f"\n📋 各類別詳細指標:")
    report_df = pd.DataFrame(results['classification_report']).T

    # 只顯示類別指標，不顯示整體統計
    class_indices = [str(i) for i in range(len(np.unique(results['predictions'])))]
    if class_names:
        class_mapping = {str(i): name for i, name in enumerate(class_names)}
        class_indices = [class_mapping.get(idx, idx) for idx in class_indices]

    for i, class_idx in enumerate(class_indices):
        if str(i) in report_df.index:
            row = report_df.loc[str(i)]
            print(f"   {class_idx:12}: 精確度={row['precision']:.3f}, 召回率={row['recall']:.3f}, F1={row['f1-score']:.3f}")

    # 混淆矩陣摘要
    cm = results['confusion_matrix']
    total_correct = np.trace(cm)
    total_samples = np.sum(cm)

    print(f"\n🎲 混淆矩陣摘要:")
    print(f"   正確預測: {total_correct}/{total_samples}")
    print(f"   錯誤預測: {total_samples - total_correct}")

    # 找出最常被誤分的類別對
    cm_no_diag = cm.copy()
    np.fill_diagonal(cm_no_diag, 0)
    if cm_no_diag.max() > 0:
        max_confusion = np.unravel_index(cm_no_diag.argmax(), cm_no_diag.shape)
        true_class = class_names[max_confusion[0]] if class_names else f"類別{max_confusion[0]}"
        pred_class = class_names[max_confusion[1]] if class_names else f"類別{max_confusion[1]}"
        print(f"   最常見誤分: {true_class} → {pred_class} ({cm_no_diag.max()} 次)")


def plot_evaluation_report(results, class_names=None, save_path=None):
    """
    視覺化評估報告

    參數:
        results (dict): evaluate_model 的結果
        class_names (list): 類別名稱
        save_path (str): 儲存路徑 (可選)
    """
    fig = plt.figure(figsize=(16, 12))

    # 1. 混淆矩陣
    plt.subplot(2, 3, 1)
    cm = results['confusion_matrix']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names if class_names else range(len(cm)),
                yticklabels=class_names if class_names else range(len(cm)))
    plt.title('混淆矩陣 (Confusion Matrix)')
    plt.xlabel('預測標籤')
    plt.ylabel('真實標籤')

    # 2. 正規化混淆矩陣
    plt.subplot(2, 3, 2)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_norm, annot=True, fmt='.3f', cmap='Blues',
                xticklabels=class_names if class_names else range(len(cm)),
                yticklabels=class_names if class_names else range(len(cm)))
    plt.title('正規化混淆矩陣')
    plt.xlabel('預測標籤')
    plt.ylabel('真實標籤')

    # 3. 各類別效能指標
    plt.subplot(2, 3, 3)
    report_df = pd.DataFrame(results['classification_report']).T

    # 只取類別指標
    num_classes = len(np.unique(results['predictions']))
    class_indices = [str(i) for i in range(num_classes)]
    class_data = report_df.loc[class_indices, ['precision', 'recall', 'f1-score']]

    if class_names:
        class_data.index = class_names[:len(class_data)]

    x = np.arange(len(class_data))
    width = 0.25

    plt.bar(x - width, class_data['precision'], width, label='精確度', alpha=0.8)
    plt.bar(x, class_data['recall'], width, label='召回率', alpha=0.8)
    plt.bar(x + width, class_data['f1-score'], width, label='F1分數', alpha=0.8)

    plt.xlabel('類別')
    plt.ylabel('分數')
    plt.title('各類別效能指標')
    plt.xticks(x, class_data.index, rotation=45)
    plt.legend()
    plt.ylim(0, 1.1)

    # 4. 預測信心分佈
    if results['probabilities'] is not None:
        plt.subplot(2, 3, 4)
        max_proba = np.max(results['probabilities'], axis=1)
        plt.hist(max_proba, bins=30, alpha=0.7, edgecolor='black')
        plt.xlabel('預測信心度')
        plt.ylabel('頻率')
        plt.title('預測信心分佈')
        plt.axvline(np.mean(max_proba), color='red', linestyle='--',
                   label=f'平均信心度: {np.mean(max_proba):.3f}')
        plt.legend()

    # 5. 類別分佈比較
    plt.subplot(2, 3, 5)
    y_test_counts = pd.Series(results['predictions']).value_counts().sort_index()
    y_pred_counts = pd.Series(results['predictions']).value_counts().sort_index()

    x = np.arange(len(y_test_counts))
    width = 0.35

    plt.bar(x - width/2, y_test_counts.values, width, label='實際', alpha=0.8)
    plt.bar(x + width/2, y_pred_counts.values, width, label='預測', alpha=0.8)

    plt.xlabel('類別')
    plt.ylabel('數量')
    plt.title('實際 vs 預測類別分佈')

    if class_names:
        plt.xticks(x, [class_names[i] for i in y_test_counts.index], rotation=45)
    else:
        plt.xticks(x, y_test_counts.index)

    plt.legend()

    # 6. 效能指標雷達圖
    plt.subplot(2, 3, 6)
    metrics = ['準確率', 'F1(Macro)', 'F1(Micro)', '精確度', '召回率']
    values = [
        results['accuracy'],
        results['f1_macro'],
        results['f1_micro'],
        results['precision_macro'],
        results['recall_macro']
    ]

    # 創建雷達圖
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
    values += values[:1]  # 閉合圖形
    angles = np.concatenate((angles, [angles[0]]))

    plt.polar(angles, values, 'o-', linewidth=2, alpha=0.7)
    plt.fill(angles, values, alpha=0.25)
    plt.thetagrids(angles[:-1] * 180/np.pi, metrics)
    plt.ylim(0, 1)
    plt.title('整體效能雷達圖')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"評估報告已儲存至: {save_path}")

    plt.show()


def plot_learning_curve(model, X, y, cv=5, train_sizes=None):
    """
    繪製學習曲線

    參數:
        model: 模型對象
        X: 特徵資料
        y: 目標資料
        cv: 交叉驗證折數
        train_sizes: 訓練集大小列表
    """
    if train_sizes is None:
        train_sizes = np.linspace(0.1, 1.0, 10)

    print("📈 計算學習曲線...")

    train_sizes, train_scores, val_scores = learning_curve(
        model, X, y, cv=cv, train_sizes=train_sizes,
        scoring='accuracy', n_jobs=-1
    )

    # 計算均值和標準差
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)

    # 繪圖
    plt.figure(figsize=(10, 6))

    plt.plot(train_sizes, train_mean, 'o-', color='blue', label='訓練分數')
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.2, color='blue')

    plt.plot(train_sizes, val_mean, 'o-', color='red', label='驗證分數')
    plt.fill_between(train_sizes, val_mean - val_std, val_mean + val_std, alpha=0.2, color='red')

    plt.xlabel('訓練集大小')
    plt.ylabel('準確率分數')
    plt.title('學習曲線')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 分析學習曲線
    final_gap = train_mean[-1] - val_mean[-1]

    print(f"📊 學習曲線分析:")
    print(f"   最終訓練分數: {train_mean[-1]:.3f} (±{train_std[-1]:.3f})")
    print(f"   最終驗證分數: {val_mean[-1]:.3f} (±{val_std[-1]:.3f})")
    print(f"   訓練驗證差距: {final_gap:.3f}")

    if final_gap > 0.1:
        print("   ⚠️ 可能存在過擬合問題")
    elif val_mean[-1] < 0.8:
        print("   ⚠️ 可能存在欠擬合問題")
    else:
        print("   ✅ 學習狀況良好")

    plt.show()


def compare_models_evaluation(models_dict, X_test, y_test, class_names=None):
    """
    比較多個模型的評估結果

    參數:
        models_dict (dict): 模型字典 {'model_name': model_object}
        X_test: 測試特徵
        y_test: 測試標籤
        class_names: 類別名稱

    回傳:
        pd.DataFrame: 比較結果表格
    """
    print("🔄 比較多個模型的效能...")

    comparison_results = []

    for name, model in models_dict.items():
        print(f"   評估 {name}...")

        # 評估模型
        results = evaluate_model(model, X_test, y_test, class_names, detailed=False)

        # 記錄結果
        comparison_results.append({
            '模型': name,
            '準確率': results['accuracy'],
            'F1-Score (Macro)': results['f1_macro'],
            'F1-Score (Micro)': results['f1_micro'],
            '精確度 (Macro)': results['precision_macro'],
            '召回率 (Macro)': results['recall_macro'],
            'ROC AUC': results['roc_auc'] if results['roc_auc'] else 'N/A'
        })

    # 轉換為DataFrame
    comparison_df = pd.DataFrame(comparison_results)
    comparison_df = comparison_df.sort_values('準確率', ascending=False)

    print("✅ 模型比較完成!")
    print("\n📊 模型效能比較:")
    print(comparison_df.round(3))

    # 視覺化比較
    plt.figure(figsize=(12, 8))

    # 準確率比較
    plt.subplot(2, 2, 1)
    plt.bar(comparison_df['模型'], comparison_df['準確率'], alpha=0.7)
    plt.title('準確率比較')
    plt.ylabel('準確率')
    plt.xticks(rotation=45)

    # F1-Score比較
    plt.subplot(2, 2, 2)
    plt.bar(comparison_df['模型'], comparison_df['F1-Score (Macro)'], alpha=0.7, color='green')
    plt.title('F1-Score (Macro) 比較')
    plt.ylabel('F1-Score')
    plt.xticks(rotation=45)

    # 精確度 vs 召回率
    plt.subplot(2, 2, 3)
    plt.scatter(comparison_df['精確度 (Macro)'], comparison_df['召回率 (Macro)'],
               s=100, alpha=0.7)
    for i, model_name in enumerate(comparison_df['模型']):
        plt.annotate(model_name,
                    (comparison_df.iloc[i]['精確度 (Macro)'], comparison_df.iloc[i]['召回率 (Macro)']),
                    xytext=(5, 5), textcoords='offset points')
    plt.xlabel('精確度 (Macro)')
    plt.ylabel('召回率 (Macro)')
    plt.title('精確度 vs 召回率')

    # 雷達圖比較
    plt.subplot(2, 2, 4)
    metrics = ['準確率', 'F1-Score (Macro)', '精確度 (Macro)', '召回率 (Macro)']

    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
    angles = np.concatenate((angles, [angles[0]]))

    for i, (_, row) in enumerate(comparison_df.iterrows()):
        values = [row['準確率'], row['F1-Score (Macro)'],
                 row['精確度 (Macro)'], row['召回率 (Macro)']]
        values += values[:1]

        plt.polar(angles, values, 'o-', linewidth=2, label=row['模型'])

    plt.thetagrids(angles[:-1] * 180/np.pi, metrics)
    plt.ylim(0, 1)
    plt.title('多模型效能比較')
    plt.legend()

    plt.tight_layout()
    plt.show()

    return comparison_df


def generate_evaluation_report(results, model_name, class_names=None, save_path=None):
    """
    生成完整的評估報告文件

    參數:
        results: 評估結果
        model_name: 模型名稱
        class_names: 類別名稱
        save_path: 儲存路徑
    """
    report = f"""
# 模型評估報告

## 模型資訊
- **模型名稱**: {model_name}
- **評估時間**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
- **測試樣本數**: {len(results['predictions'])}
- **類別數量**: {len(np.unique(results['predictions']))}

## 整體效能指標

| 指標 | 分數 |
|------|------|
| 準確率 (Accuracy) | {results['accuracy']:.3f} |
| F1-Score (Macro) | {results['f1_macro']:.3f} |
| F1-Score (Micro) | {results['f1_micro']:.3f} |
| 精確度 (Macro) | {results['precision_macro']:.3f} |
| 召回率 (Macro) | {results['recall_macro']:.3f} |
| ROC AUC | {results['roc_auc']:.3f if results['roc_auc'] else 'N/A'} |

## 各類別詳細指標

"""

    # 添加各類別指標
    report_df = pd.DataFrame(results['classification_report']).T
    num_classes = len(np.unique(results['predictions']))

    for i in range(num_classes):
        class_name = class_names[i] if class_names else f"類別 {i}"
        if str(i) in report_df.index:
            row = report_df.loc[str(i)]
            report += f"### {class_name}\n"
            report += f"- 精確度: {row['precision']:.3f}\n"
            report += f"- 召回率: {row['recall']:.3f}\n"
            report += f"- F1-Score: {row['f1-score']:.3f}\n"
            report += f"- 支援數: {int(row['support'])}\n\n"

    # 混淆矩陣
    report += "## 混淆矩陣\n\n"
    cm = results['confusion_matrix']
    report += "```\n"
    report += "實際\\預測  "
    for i in range(len(cm)):
        class_name = class_names[i] if class_names else f"C{i}"
        report += f"{class_name:>8}"
    report += "\n"

    for i, row in enumerate(cm):
        class_name = class_names[i] if class_names else f"C{i}"
        report += f"{class_name:<8}  "
        for val in row:
            report += f"{val:>8}"
        report += "\n"
    report += "```\n\n"

    # 效能分析
    accuracy = results['accuracy']
    if accuracy >= 0.95:
        performance_analysis = "模型表現優秀，準確率很高。"
    elif accuracy >= 0.90:
        performance_analysis = "模型表現良好，達到實用水準。"
    elif accuracy >= 0.80:
        performance_analysis = "模型表現中等，可考慮進一步優化。"
    else:
        performance_analysis = "模型表現需要改善，建議調整演算法或特徵。"

    report += f"## 效能分析\n\n{performance_analysis}\n"

    # 儲存報告
    if save_path:
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(report)
        print(f"✅ 評估報告已儲存至: {save_path}")

    return report


if __name__ == "__main__":
    # 測試範例
    print("模型評估工具測試")

    from sklearn.datasets import load_iris
    from sklearn.model_selection import train_test_split
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier

    # 載入資料
    data = load_iris()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)
    class_names = data.target_names

    # 分割資料
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # 訓練模型
    lr_model = LogisticRegression(random_state=42)
    rf_model = RandomForestClassifier(random_state=42)

    lr_model.fit(X_train, y_train)
    rf_model.fit(X_train, y_train)

    # 評估單一模型
    lr_results = evaluate_model(lr_model, X_test, y_test, class_names)

    # 視覺化評估
    plot_evaluation_report(lr_results, class_names)

    # 比較多個模型
    models = {
        '邏輯迴歸': lr_model,
        '隨機森林': rf_model
    }

    comparison = compare_models_evaluation(models, X_test, y_test, class_names)

    print("測試完成！")