"""
快速資料檢查工具 (Quick Data Check Tools)
=================================================

這個模組提供快速檢查和分析資料集的函數。
使用方法：
    from quick_check import quick_data_check, check_target_balance
    numeric_cols, cat_cols = quick_data_check(data)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def quick_data_check(data, show_plots=True):
    """
    快速資料檢查函數 - 5分鐘了解你的資料集

    參數:
        data (pd.DataFrame): 要檢查的資料集
        show_plots (bool): 是否顯示視覺化圖表

    回傳:
        tuple: (數值特徵列表, 類別特徵列表)
    """
    print("=" * 60)
    print("📊 快速資料檢查報告")
    print("=" * 60)

    # 1. 基本資訊
    print(f"📋 資料基本資訊:")
    print(f"   資料形狀: {data.shape[0]:,} 列 × {data.shape[1]} 欄")
    print(f"   記憶體使用: {data.memory_usage().sum() / 1024**2:.2f} MB")
    print(f"   總資料點數: {data.size:,}")

    # 2. 資料類型分析
    print(f"\n🔍 資料類型分佈:")
    dtype_counts = data.dtypes.value_counts()
    for dtype, count in dtype_counts.items():
        print(f"   {dtype}: {count} 欄")

    # 3. 遺失值檢查
    print(f"\n❗ 遺失值檢查:")
    missing = data.isnull().sum()
    total_missing = missing.sum()

    if total_missing == 0:
        print("   ✅ 無遺失值！資料完整")
    else:
        print(f"   ⚠️ 發現 {total_missing:,} 個遺失值")
        missing_cols = missing[missing > 0]
        for col, count in missing_cols.items():
            percentage = (count / len(data)) * 100
            print(f"   {col}: {count:,} ({percentage:.1f}%)")

    # 4. 識別數值和類別特徵
    numeric_cols = data.select_dtypes(include=['int64', 'float64']).columns.tolist()
    categorical_cols = data.select_dtypes(include=['object']).columns.tolist()

    print(f"\n📈 數值特徵 ({len(numeric_cols)} 個):")
    if len(numeric_cols) > 0:
        print(f"   {', '.join(numeric_cols)}")

        # 數值特徵統計
        print(f"\n📊 數值特徵統計摘要:")
        desc = data[numeric_cols].describe()
        print(desc.round(2))

        # 檢查可能的異常值
        print(f"\n🔍 異常值檢查 (使用 IQR 方法):")
        for col in numeric_cols:
            Q1 = data[col].quantile(0.25)
            Q3 = data[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers = ((data[col] < lower_bound) | (data[col] > upper_bound)).sum()
            if outliers > 0:
                percentage = (outliers / len(data)) * 100
                print(f"   {col}: {outliers} 個可能異常值 ({percentage:.1f}%)")
    else:
        print("   無數值特徵")

    print(f"\n🏷️ 類別特徵 ({len(categorical_cols)} 個):")
    if len(categorical_cols) > 0:
        for col in categorical_cols:
            unique_count = data[col].nunique()
            print(f"   {col}: {unique_count} 個唯一值")

            # 顯示前幾個值
            if unique_count <= 10:
                values = data[col].value_counts().head(5)
                print(f"      最常見值: {dict(values)}")
            elif unique_count <= 50:
                print(f"      樣本值: {list(data[col].unique()[:5])}")
            else:
                print(f"      樣本值: {list(data[col].unique()[:3])}... (太多，只顯示前3個)")
    else:
        print("   無類別特徵")

    # 5. 相關性分析 (如果有數值特徵)
    if len(numeric_cols) > 1 and show_plots:
        print(f"\n📈 數值特徵相關性分析:")
        correlation_matrix = data[numeric_cols].corr()

        # 找出高相關性的特徵對
        high_corr_pairs = []
        for i in range(len(correlation_matrix.columns)):
            for j in range(i+1, len(correlation_matrix.columns)):
                corr_value = correlation_matrix.iloc[i, j]
                if abs(corr_value) > 0.7:
                    high_corr_pairs.append((
                        correlation_matrix.columns[i],
                        correlation_matrix.columns[j],
                        corr_value
                    ))

        if high_corr_pairs:
            print("   ⚠️ 發現高相關性特徵對 (|r| > 0.7):")
            for col1, col2, corr in high_corr_pairs:
                print(f"   {col1} ↔ {col2}: {corr:.3f}")
        else:
            print("   ✅ 無高相關性特徵對")

    # 6. 建議
    print(f"\n💡 資料處理建議:")
    suggestions = []

    if len(numeric_cols) > 0:
        suggestions.append("數值特徵: 建議使用 StandardScaler 進行標準化")

    if len(categorical_cols) > 0:
        high_cardinality_cols = [col for col in categorical_cols if data[col].nunique() > 20]
        if high_cardinality_cols:
            suggestions.append(f"高基數類別特徵 {high_cardinality_cols}: 考慮使用 Target Encoding 或降維")
        else:
            suggestions.append("類別特徵: 建議使用 OneHotEncoder 進行編碼")

    if total_missing > 0:
        suggestions.append("遺失值: 需要處理遺失值 (填補或刪除)")

    for i, suggestion in enumerate(suggestions, 1):
        print(f"   {i}. {suggestion}")

    print("=" * 60)

    return numeric_cols, categorical_cols


def check_target_balance(data, target_col, show_plot=True):
    """
    檢查目標變數的類別平衡

    參數:
        data (pd.DataFrame): 資料集
        target_col (str): 目標變數欄位名稱
        show_plot (bool): 是否顯示分佈圖

    回傳:
        dict: 類別分佈資訊
    """
    print(f"\n🎯 目標變數 '{target_col}' 分佈分析:")
    print("-" * 40)

    # 計算類別分佈
    value_counts = data[target_col].value_counts()
    percentages = data[target_col].value_counts(normalize=True) * 100

    print("類別分佈:")
    for category, count in value_counts.items():
        percentage = percentages[category]
        print(f"  {category}: {count:,} ({percentage:.1f}%)")

    # 判斷是否平衡
    min_percentage = percentages.min()
    max_percentage = percentages.max()
    ratio = max_percentage / min_percentage

    print(f"\n平衡性分析:")
    print(f"  最大類別比例: {max_percentage:.1f}%")
    print(f"  最小類別比例: {min_percentage:.1f}%")
    print(f"  比例差異: {ratio:.2f}x")

    if ratio <= 1.5:
        balance_status = "✅ 高度平衡"
        recommendation = "可以使用標準的訓練方式"
    elif ratio <= 3:
        balance_status = "⚠️ 輕微不平衡"
        recommendation = "建議使用分層抽樣 (stratify)"
    elif ratio <= 10:
        balance_status = "❌ 中度不平衡"
        recommendation = "建議使用 class_weight='balanced' 或重新採樣"
    else:
        balance_status = "🚨 嚴重不平衡"
        recommendation = "建議使用 SMOTE 或其他重新採樣技術"

    print(f"  平衡狀態: {balance_status}")
    print(f"  建議: {recommendation}")

    # 視覺化
    if show_plot:
        plt.figure(figsize=(10, 6))

        # 長條圖
        plt.subplot(1, 2, 1)
        bars = plt.bar(range(len(value_counts)), value_counts.values)
        plt.xticks(range(len(value_counts)), value_counts.index, rotation=45)
        plt.title(f'{target_col} 類別分佈 (數量)')
        plt.ylabel('數量')

        # 在長條上顯示數值
        for bar, count in zip(bars, value_counts.values):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01*max(value_counts.values),
                    f'{count:,}', ha='center', va='bottom')

        # 圓餅圖
        plt.subplot(1, 2, 2)
        plt.pie(value_counts.values, labels=value_counts.index, autopct='%1.1f%%', startangle=90)
        plt.title(f'{target_col} 類別分佈 (比例)')

        plt.tight_layout()
        plt.show()

    return {
        'value_counts': value_counts,
        'percentages': percentages,
        'balance_ratio': ratio,
        'status': balance_status,
        'recommendation': recommendation
    }


def data_quality_report(data, target_col=None):
    """
    生成完整的資料品質報告

    參數:
        data (pd.DataFrame): 資料集
        target_col (str): 目標變數欄位名稱 (可選)

    回傳:
        dict: 完整的資料品質報告
    """
    print("🔍 生成完整資料品質報告...")

    # 基本檢查
    numeric_cols, categorical_cols = quick_data_check(data, show_plots=False)

    # 目標變數分析
    target_info = None
    if target_col and target_col in data.columns:
        target_info = check_target_balance(data, target_col, show_plot=False)

    # 資料品質評分
    score = 100
    issues = []

    # 遺失值扣分
    missing_percentage = (data.isnull().sum().sum() / data.size) * 100
    if missing_percentage > 0:
        score -= min(missing_percentage * 2, 30)  # 最多扣30分
        issues.append(f"遺失值: {missing_percentage:.1f}%")

    # 異常值檢查
    outlier_cols = []
    if len(numeric_cols) > 0:
        for col in numeric_cols:
            Q1 = data[col].quantile(0.25)
            Q3 = data[col].quantile(0.75)
            IQR = Q3 - Q1
            outliers = ((data[col] < (Q1 - 1.5 * IQR)) | (data[col] > (Q3 + 1.5 * IQR))).sum()
            if outliers / len(data) > 0.05:  # 超過5%的異常值
                outlier_cols.append(col)

        if outlier_cols:
            score -= len(outlier_cols) * 5  # 每個有異常值的欄位扣5分
            issues.append(f"異常值欄位: {outlier_cols}")

    # 類別不平衡扣分
    if target_info and target_info['balance_ratio'] > 3:
        score -= min((target_info['balance_ratio'] - 3) * 5, 20)  # 最多扣20分
        issues.append(f"目標變數不平衡: {target_info['balance_ratio']:.1f}x")

    score = max(score, 0)  # 分數不能低於0

    # 品質等級
    if score >= 90:
        quality_grade = "A (優秀)"
    elif score >= 80:
        quality_grade = "B (良好)"
    elif score >= 70:
        quality_grade = "C (普通)"
    elif score >= 60:
        quality_grade = "D (需改善)"
    else:
        quality_grade = "F (差)"

    print(f"\n📊 資料品質評估:")
    print(f"   品質分數: {score:.0f}/100")
    print(f"   品質等級: {quality_grade}")

    if issues:
        print(f"\n⚠️ 發現的問題:")
        for issue in issues:
            print(f"   - {issue}")
    else:
        print(f"\n✅ 資料品質優秀，無明顯問題！")

    return {
        'numeric_columns': numeric_cols,
        'categorical_columns': categorical_cols,
        'target_info': target_info,
        'quality_score': score,
        'quality_grade': quality_grade,
        'issues': issues
    }


if __name__ == "__main__":
    # 測試範例
    print("快速資料檢查工具測試")
    print("使用 sklearn 的 Iris 資料集進行測試...")

    from sklearn.datasets import load_iris

    # 載入資料
    iris = load_iris()
    data = pd.DataFrame(iris.data, columns=iris.feature_names)
    data['target'] = iris.target

    # 執行快速檢查
    numeric_cols, cat_cols = quick_data_check(data)

    # 檢查目標變數
    target_info = check_target_balance(data, 'target')

    # 完整品質報告
    quality_report = data_quality_report(data, 'target')