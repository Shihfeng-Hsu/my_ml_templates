"""
預處理決策工具 (Preprocessing Decision Tools)
=================================================

這個模組提供自動化的預處理決策和執行函數。
使用方法:
    from preprocessing import decide_preprocessing, auto_preprocess
    plan = decide_preprocessing(numeric_cols, categorical_cols, target_col)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer


def decide_preprocessing(numeric_cols, categorical_cols, target_col, data=None):
    """
    根據資料特徵自動決定預處理策略

    參數:
        numeric_cols (list): 數值特徵欄位列表
        categorical_cols (list): 類別特徵欄位列表
        target_col (str): 目標變數欄位名稱
        data (pd.DataFrame): 資料集 (用於進階分析，可選)

    回傳:
        dict: 預處理計畫和程式碼
    """
    print("🔧 分析資料特徵並制定預處理策略...")

    preprocessing_plan = {
        'numeric': None,
        'categorical': None,
        'target': None,
        'missing_values': None,
        'outliers': None,
        'feature_selection': None
    }

    # 1. 數值特徵處理策略
    if len(numeric_cols) > 0:
        if data is not None:
            # 檢查數值範圍來決定縮放方式
            ranges = []
            for col in numeric_cols:
                col_range = data[col].max() - data[col].min()
                ranges.append(col_range)

            max_range = max(ranges)
            min_range = min(ranges)
            range_ratio = max_range / min_range if min_range > 0 else float('inf')

            if range_ratio > 100:  # 如果數值範圍差異很大
                scaling_method = 'StandardScaler'
                reason = '特徵範圍差異很大，使用標準化統一尺度'
            else:
                scaling_method = 'StandardScaler'  # 預設用標準化
                reason = '標準化到均值0、標準差1，適合大多數演算法'
        else:
            scaling_method = 'StandardScaler'
            reason = '預設使用標準化，適合大多數機器學習演算法'

        preprocessing_plan['numeric'] = {
            'method': scaling_method,
            'reason': reason,
            'columns': numeric_cols,
            'code': f'''
# 數值特徵標準化
from sklearn.preprocessing import {scaling_method}

scaler = {scaling_method}()
scaled_features = scaler.fit_transform(data[{numeric_cols}])
scaled_df = pd.DataFrame(scaled_features,
                        columns=scaler.get_feature_names_out({numeric_cols}))
''',
            'implementation': lambda df, cols: standardize_numeric(df, cols, scaling_method)
        }

    # 2. 類別特徵處理策略
    if len(categorical_cols) > 0:
        # 移除目標變數（如果在類別特徵中）
        feature_categorical_cols = [col for col in categorical_cols if col != target_col]

        if feature_categorical_cols:
            if data is not None:
                # 檢查基數來決定編碼方式
                high_cardinality_cols = []
                low_cardinality_cols = []

                for col in feature_categorical_cols:
                    unique_count = data[col].nunique()
                    if unique_count > 20:
                        high_cardinality_cols.append(col)
                    else:
                        low_cardinality_cols.append(col)

                if high_cardinality_cols:
                    encoding_method = 'Mixed (OneHot + Target Encoding)'
                    reason = f'低基數特徵用OneHot，高基數特徵 {high_cardinality_cols} 建議用Target Encoding'
                else:
                    encoding_method = 'OneHotEncoder'
                    reason = '所有類別特徵基數較低，適合使用獨熱編碼'
            else:
                encoding_method = 'OneHotEncoder'
                reason = '預設使用獨熱編碼，將類別轉換為二進位特徵'

            preprocessing_plan['categorical'] = {
                'method': encoding_method,
                'reason': reason,
                'columns': feature_categorical_cols,
                'high_cardinality': high_cardinality_cols if data is not None else [],
                'low_cardinality': low_cardinality_cols if data is not None else feature_categorical_cols,
                'code': f'''
# 類別特徵編碼
from sklearn.preprocessing import OneHotEncoder

categorical_columns = [col for col in {categorical_cols} if col != '{target_col}']
encoder = OneHotEncoder(sparse_output=False, drop='first')
encoded_features = encoder.fit_transform(data[categorical_columns])
encoded_df = pd.DataFrame(encoded_features,
                         columns=encoder.get_feature_names_out(categorical_columns))
''',
                'implementation': lambda df, cols: encode_categorical(df, cols)
            }

    # 3. 目標變數處理策略
    if data is not None and target_col in data.columns:
        if data[target_col].dtype == 'object':
            target_method = 'LabelEncoder'
            reason = '類別型目標變數，轉換為數值編碼'
            unique_values = data[target_col].unique()
        else:
            target_method = '無需處理'
            reason = '已經是數值型'
            unique_values = None
    else:
        target_method = 'LabelEncoder'
        reason = '預設使用標籤編碼轉換目標變數'
        unique_values = None

    preprocessing_plan['target'] = {
        'method': target_method,
        'reason': reason,
        'unique_values': unique_values,
        'code': f'''
# 目標變數編碼
if data['{target_col}'].dtype == 'object':
    data['{target_col}'] = data['{target_col}'].astype('category').cat.codes
''',
        'implementation': lambda df, col: encode_target(df, col)
    }

    # 4. 遺失值處理策略
    if data is not None:
        missing_info = data.isnull().sum()
        cols_with_missing = missing_info[missing_info > 0].index.tolist()

        if cols_with_missing:
            preprocessing_plan['missing_values'] = {
                'method': 'SimpleImputer',
                'reason': f'發現 {len(cols_with_missing)} 個欄位有遺失值',
                'columns': cols_with_missing,
                'strategy': {
                    'numeric': 'median',  # 數值用中位數
                    'categorical': 'most_frequent'  # 類別用眾數
                },
                'code': '''
# 處理遺失值
from sklearn.impute import SimpleImputer

# 數值特徵用中位數填補
num_imputer = SimpleImputer(strategy='median')
cat_imputer = SimpleImputer(strategy='most_frequent')
''',
                'implementation': lambda df: handle_missing_values(df, numeric_cols, categorical_cols)
            }

    # 5. 異常值處理建議
    if data is not None and len(numeric_cols) > 0:
        outlier_cols = []
        for col in numeric_cols:
            Q1 = data[col].quantile(0.25)
            Q3 = data[col].quantile(0.75)
            IQR = Q3 - Q1
            outliers = ((data[col] < (Q1 - 1.5 * IQR)) | (data[col] > (Q3 + 1.5 * IQR))).sum()
            if outliers / len(data) > 0.05:  # 超過5%
                outlier_cols.append((col, outliers))

        if outlier_cols:
            preprocessing_plan['outliers'] = {
                'method': 'IQR Clipping',
                'reason': f'發現 {len(outlier_cols)} 個特徵有顯著異常值',
                'columns': outlier_cols,
                'code': '''
# 異常值處理 (IQR方法)
def handle_outliers_iqr(df, columns):
    for col in columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        df[col] = df[col].clip(lower_bound, upper_bound)
    return df
''',
                'implementation': lambda df: handle_outliers(df, [col[0] for col in outlier_cols])
            }

    # 輸出處理策略摘要
    print("\n📋 預處理策略摘要:")
    print("-" * 50)

    for step, plan in preprocessing_plan.items():
        if plan is not None:
            print(f"✅ {step.replace('_', ' ').title()}: {plan['method']}")
            print(f"   原因: {plan['reason']}")
            if 'columns' in plan and plan['columns']:
                print(f"   影響欄位: {len(plan['columns'])} 個")

    return preprocessing_plan


def auto_preprocess(data, target_col, numeric_cols=None, categorical_cols=None):
    """
    自動執行完整的資料預處理

    參數:
        data (pd.DataFrame): 原始資料集
        target_col (str): 目標變數欄位名稱
        numeric_cols (list): 數值特徵欄位 (可選，會自動偵測)
        categorical_cols (list): 類別特徵欄位 (可選，會自動偵測)

    回傳:
        tuple: (處理後的特徵X, 處理後的目標y, 預處理器物件)
    """
    print("🚀 開始自動預處理...")

    # 自動偵測特徵類型
    if numeric_cols is None:
        numeric_cols = data.select_dtypes(include=['int64', 'float64']).columns.tolist()

    if categorical_cols is None:
        categorical_cols = data.select_dtypes(include=['object']).columns.tolist()

    # 確保目標變數不在特徵中
    if target_col in numeric_cols:
        numeric_cols.remove(target_col)
    if target_col in categorical_cols:
        categorical_cols.remove(target_col)

    # 複製資料避免修改原始資料
    processed_data = data.copy()

    # 1. 處理遺失值
    print("1️⃣ 處理遺失值...")
    processed_data = handle_missing_values(processed_data, numeric_cols, categorical_cols)

    # 2. 處理異常值
    print("2️⃣ 處理異常值...")
    processed_data = handle_outliers(processed_data, numeric_cols)

    # 3. 標準化數值特徵
    print("3️⃣ 標準化數值特徵...")
    scaler = None
    if len(numeric_cols) > 0:
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(processed_data[numeric_cols])
        scaled_df = pd.DataFrame(
            scaled_features,
            columns=[f"{col}_scaled" for col in numeric_cols],
            index=processed_data.index
        )

        # 替換原始數值特徵
        processed_data = processed_data.drop(columns=numeric_cols)
        processed_data = pd.concat([processed_data, scaled_df], axis=1)
        numeric_cols = scaled_df.columns.tolist()

    # 4. 編碼類別特徵
    print("4️⃣ 編碼類別特徵...")
    encoder = None
    feature_categorical_cols = [col for col in categorical_cols if col != target_col]

    if len(feature_categorical_cols) > 0:
        encoder = OneHotEncoder(sparse_output=False, drop='first')
        encoded_features = encoder.fit_transform(processed_data[feature_categorical_cols])
        encoded_df = pd.DataFrame(
            encoded_features,
            columns=encoder.get_feature_names_out(feature_categorical_cols),
            index=processed_data.index
        )

        # 替換原始類別特徵
        processed_data = processed_data.drop(columns=feature_categorical_cols)
        processed_data = pd.concat([processed_data, encoded_df], axis=1)

    # 5. 處理目標變數
    print("5️⃣ 處理目標變數...")
    if processed_data[target_col].dtype == 'object':
        processed_data[target_col] = processed_data[target_col].astype('category').cat.codes

    # 分離特徵和目標
    X = processed_data.drop(columns=[target_col])
    y = processed_data[target_col]

    print(f"✅ 預處理完成!")
    print(f"   特徵形狀: {X.shape}")
    print(f"   目標變數唯一值數量: {y.nunique()}")

    preprocessors = {
        'scaler': scaler,
        'encoder': encoder,
        'feature_names': X.columns.tolist()
    }

    return X, y, preprocessors


def standardize_numeric(data, numeric_cols, method='StandardScaler'):
    """標準化數值特徵"""
    if method == 'StandardScaler':
        scaler = StandardScaler()
    elif method == 'MinMaxScaler':
        scaler = MinMaxScaler()
    else:
        scaler = StandardScaler()

    scaled_features = scaler.fit_transform(data[numeric_cols])
    scaled_df = pd.DataFrame(
        scaled_features,
        columns=scaler.get_feature_names_out(numeric_cols)
    )
    return scaled_df, scaler


def encode_categorical(data, categorical_cols, method='OneHot'):
    """編碼類別特徵"""
    if method == 'OneHot':
        encoder = OneHotEncoder(sparse_output=False, drop='first')
        encoded_features = encoder.fit_transform(data[categorical_cols])
        encoded_df = pd.DataFrame(
            encoded_features,
            columns=encoder.get_feature_names_out(categorical_cols)
        )
        return encoded_df, encoder
    else:
        # Label Encoding for high cardinality
        encoded_data = data[categorical_cols].copy()
        encoders = {}
        for col in categorical_cols:
            le = LabelEncoder()
            encoded_data[col] = le.fit_transform(encoded_data[col].astype(str))
            encoders[col] = le
        return encoded_data, encoders


def encode_target(data, target_col):
    """編碼目標變數"""
    if data[target_col].dtype == 'object':
        return data[target_col].astype('category').cat.codes
    else:
        return data[target_col]


def handle_missing_values(data, numeric_cols, categorical_cols):
    """處理遺失值"""
    processed_data = data.copy()

    # 數值特徵用中位數填補
    if len(numeric_cols) > 0:
        num_imputer = SimpleImputer(strategy='median')
        processed_data[numeric_cols] = num_imputer.fit_transform(processed_data[numeric_cols])

    # 類別特徵用眾數填補
    if len(categorical_cols) > 0:
        cat_imputer = SimpleImputer(strategy='most_frequent')
        processed_data[categorical_cols] = cat_imputer.fit_transform(processed_data[categorical_cols])

    return processed_data


def handle_outliers(data, numeric_cols, method='iqr'):
    """處理異常值"""
    processed_data = data.copy()

    for col in numeric_cols:
        if col in processed_data.columns:
            if method == 'iqr':
                Q1 = processed_data[col].quantile(0.25)
                Q3 = processed_data[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                processed_data[col] = processed_data[col].clip(lower_bound, upper_bound)
            elif method == 'zscore':
                mean = processed_data[col].mean()
                std = processed_data[col].std()
                processed_data[col] = processed_data[col].clip(mean - 3*std, mean + 3*std)

    return processed_data


def create_preprocessing_pipeline(numeric_cols, categorical_cols):
    """
    創建 sklearn Pipeline 對象

    參數:
        numeric_cols (list): 數值特徵欄位
        categorical_cols (list): 類別特徵欄位

    回傳:
        sklearn.Pipeline: 預處理管線
    """
    from sklearn.pipeline import Pipeline
    from sklearn.compose import ColumnTransformer

    # 數值特徵管線
    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # 類別特徵管線
    categorical_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('encoder', OneHotEncoder(drop='first', sparse_output=False))
    ])

    # 組合管線
    preprocessor = ColumnTransformer([
        ('numeric', numeric_pipeline, numeric_cols),
        ('categorical', categorical_pipeline, categorical_cols)
    ])

    return preprocessor


if __name__ == "__main__":
    # 測試範例
    print("預處理工具測試")

    from sklearn.datasets import load_titanic
    import seaborn as sns

    # 載入鐵達尼號資料集 (有遺失值和類別特徵)
    titanic = sns.load_dataset('titanic')

    # 簡化資料集
    data = titanic[['age', 'fare', 'sex', 'class', 'survived']].copy()

    print("原始資料:")
    print(data.head())
    print("\n資料資訊:")
    print(data.info())

    # 識別特徵類型
    numeric_cols = ['age', 'fare']
    categorical_cols = ['sex', 'class']
    target_col = 'survived'

    # 制定預處理策略
    plan = decide_preprocessing(numeric_cols, categorical_cols, target_col, data)

    # 自動預處理
    X, y, preprocessors = auto_preprocess(data, target_col)

    print(f"\n預處理後特徵形狀: {X.shape}")
    print(f"特徵欄位: {X.columns.tolist()}")