# 🎯 機器學習萬能模板 (ML Universal Templates)

這是一套完整的機器學習模板工具包，專為解決「知道每個步驟但不知道如何開始」的問題而設計。從零到完整模型，只需要幾行程式碼！

## 🚀 快速開始 - 5分鐘上手

```python
# 只需要這幾行程式碼就能完成整個機器學習專案！
from workflow import quick_ml_pipeline
import pandas as pd

# 載入你的資料
data = pd.read_csv('your_data.csv')

# 一鍵執行完整機器學習管線
results = quick_ml_pipeline(data, 'target_column_name', 'My_Project')

# 檢查結果
if results['success']:
    print(f"🎉 成功！最佳準確率: {results['results']['training']['best_accuracy']:.3f}")
    print(f"💾 結果已儲存至: {results['output_directory']}")
```

就是這麼簡單！無需思考預處理、演算法選擇、評估方法 - 全部自動處理！

## 📁 檔案結構

```
my_ml_templates/
├── README.md              # 本說明檔案
├── quick_check.py          # 📊 快速資料檢查工具
├── preprocessing.py        # 🔧 預處理決策工具
├── model_training.py       # 🤖 模型訓練工具
├── evaluation.py          # 📈 模型評估工具
└── workflow.py            # 🔄 完整工作流程
```

## 🎯 三種使用方式

### 方式1: 一鍵完成 (推薦給新手)

最簡單的方式，適合快速原型開發：

```python
from workflow import quick_ml_pipeline

# 一行解決所有問題
results = quick_ml_pipeline(data, 'target_column')
```

### 方式2: 模組化使用 (推薦給進階用戶)

分步驟執行，可以自定義每個階段：

```python
from workflow import MLWorkflow

# 創建工作流程
workflow = MLWorkflow(data, 'target_column', 'My_Project')

# 分步執行
workflow.step1_data_exploration()    # 資料探索
workflow.step2_preprocessing()       # 預處理
workflow.step3_model_training()      # 模型訓練
workflow.step4_evaluation()          # 評估

# 或者一次執行全部
results = workflow.run_complete_pipeline()
```

### 方式3: 單獨使用工具 (推薦給專家)

使用單個工具函數進行特定任務：

```python
from quick_check import quick_data_check
from preprocessing import auto_preprocess
from model_training import auto_train_classify
from evaluation import evaluate_model

# 資料檢查
numeric_cols, cat_cols = quick_data_check(data)

# 自動預處理
X, y, preprocessors = auto_preprocess(data, 'target_column')

# 訓練比較多種模型
results = auto_train_classify(X, y)

# 評估最佳模型
evaluation = evaluate_model(results['best_model'], X_test, y_test)
```

## 🛠️ 詳細功能說明

### 📊 quick_check.py - 資料檢查工具

```python
from quick_check import quick_data_check, check_target_balance

# 5分鐘了解你的資料集
numeric_cols, categorical_cols = quick_data_check(data)

# 檢查目標變數平衡
target_info = check_target_balance(data, 'target_column')
```

**功能：**
- 自動檢測資料類型和品質
- 遺失值分析
- 異常值檢測
- 類別平衡檢查
- 自動生成資料品質評分

### 🔧 preprocessing.py - 預處理決策工具

```python
from preprocessing import decide_preprocessing, auto_preprocess

# 自動決定最佳預處理策略
plan = decide_preprocessing(numeric_cols, categorical_cols, 'target_column', data)

# 一鍵執行預處理
X, y, preprocessors = auto_preprocess(data, 'target_column')
```

**功能：**
- 智能選擇標準化方法
- 自動處理遺失值
- 獨熱編碼類別變數
- 異常值處理
- 目標變數編碼

### 🤖 model_training.py - 模型訓練工具

```python
from model_training import auto_train_classify, hyperparameter_tuning

# 自動訓練多種演算法並比較
results = auto_train_classify(X, y, algorithms=['logistic_ova', 'logistic_ovo', 'random_forest'])

# 自動超參數調整
best_params = hyperparameter_tuning('logistic', X, y)
```

**功能：**
- 支援多種演算法 (邏輯迴歸、隨機森林、SVM等)
- 一對多 vs 一對一策略比較
- 自動交叉驗證
- 智能超參數調整
- 訓練時間分析

### 📈 evaluation.py - 模型評估工具

```python
from evaluation import evaluate_model, plot_evaluation_report

# 全面評估模型
evaluation = evaluate_model(model, X_test, y_test, class_names)

# 生成視覺化報告
plot_evaluation_report(evaluation, class_names)
```

**功能：**
- 多種評估指標 (準確率、F1、精確度、召回率)
- 混淆矩陣視覺化
- ROC/AUC 分析
- 學習曲線
- 模型比較報告

## 🎓 學習路徑建議

### 第1週：熟悉基本流程
```python
# 每天練習這個流程10次，用不同資料集
from workflow import quick_ml_pipeline
results = quick_ml_pipeline(data, 'target_column')
```

### 第2週：理解各個步驟
```python
# 分步驟執行，觀察每個階段的輸出
workflow = MLWorkflow(data, 'target_column')
workflow.step1_data_exploration()  # 看看資料探索結果
workflow.step2_preprocessing()     # 看看預處理策略
# ...依此類推
```

### 第3-4週：自定義和優化
```python
# 嘗試不同演算法組合
results = auto_train_classify(X, y, algorithms=['logistic_ova', 'svm', 'random_forest'])

# 深入評估分析
evaluation = evaluate_model(model, X_test, y_test)
plot_evaluation_report(evaluation)
```

## 🎯 實際應用範例

### 範例1: 鳶尾花分類 (初學者)

```python
from sklearn.datasets import load_iris
from workflow import quick_ml_pipeline

# 載入經典資料集
iris = load_iris()
data = pd.DataFrame(iris.data, columns=iris.feature_names)
data['species'] = iris.target

# 一行完成分類任務
results = quick_ml_pipeline(data, 'species', 'Iris_Classification')

print(f"最佳準確率: {results['results']['training']['best_accuracy']:.3f}")
```

### 範例2: 房價預測 (中級)

```python
from workflow import MLWorkflow

# 假設你有房價資料
workflow = MLWorkflow(house_data, 'price', 'House_Price_Prediction')

# 逐步執行並自定義
workflow.step1_data_exploration()

# 檢查資料品質報告
quality = workflow.results['exploration']['quality_report']
print(f"資料品質等級: {quality['quality_grade']}")

# 繼續執行
workflow.step2_preprocessing()
workflow.step3_model_training(algorithms=['random_forest', 'svm'])
workflow.step4_evaluation()

# 儲存結果
workflow.save_results('./house_price_results')
```

### 範例3: 客戶流失預測 (進階)

```python
# 使用單獨工具進行精細控制
from quick_check import data_quality_report
from preprocessing import decide_preprocessing, auto_preprocess
from model_training import auto_train_classify, hyperparameter_tuning
from evaluation import evaluate_model, compare_models_evaluation

# 深度資料分析
quality_report = data_quality_report(customer_data, 'churn')

# 自定義預處理策略
preprocessing_plan = decide_preprocessing(numeric_cols, categorical_cols, 'churn', customer_data)
X, y, preprocessors = auto_preprocess(customer_data, 'churn')

# 多演算法比較
results = auto_train_classify(X, y, algorithms=['logistic_ova', 'random_forest', 'svm'])

# 超參數優化最佳模型
best_params = hyperparameter_tuning('random_forest', X, y)

# 詳細評估分析
evaluation = evaluate_model(results['best_model'], X_test, y_test)
```

## ⚡ 常見問題解答

### Q: 我的資料很亂，有很多遺失值怎麼辦？
A: 不用擔心！工具會自動檢測並處理遺失值。數值欄位用中位數填補，類別欄位用眾數填補。

### Q: 我不知道該選什麼演算法？
A: 預設會自動嘗試多種演算法並選擇最佳的。對於多類別分類，一般邏輯迴歸就很好用！

### Q: 如何知道我的模型好不好？
A: 工具會自動生成品質評分：
- A等 (>90%): 優秀 🌟
- B等 (80-90%): 良好 👍
- C等 (70-80%): 普通 ⚠️
- D等 (<70%): 需改善 ❌

### Q: 我想要更多控制權怎麼辦？
A: 使用模組化方式！每個步驟都可以單獨調用和自定義。

### Q: 資料太大怎麼辦？
A: 工具會自動檢測資料大小並選擇適合的演算法。大資料會優先使用快速演算法。

## 🔧 高級用法

### 自定義演算法列表
```python
# 只測試特定演算法
results = auto_train_classify(X, y, algorithms=['logistic_ova', 'random_forest'])

# 包含SVM (較慢但可能更準確)
results = auto_train_classify(X, y, algorithms=['logistic_ova', 'random_forest', 'svm'])
```

### 調整交叉驗證
```python
# 使用10折交叉驗證
results = auto_train_classify(X, y, cv_folds=10)
```

### 自定義預處理
```python
from preprocessing import standardize_numeric, encode_categorical

# 手動控制預處理步驟
scaled_df, scaler = standardize_numeric(data, numeric_cols, method='MinMaxScaler')
encoded_df, encoder = encode_categorical(data, categorical_cols)
```

### 生成詳細報告
```python
from evaluation import generate_evaluation_report

# 生成Markdown報告
report = generate_evaluation_report(
    evaluation_results,
    "我的模型",
    class_names,
    save_path="./model_report.md"
)
```

## 🎯 專案範本生成

```python
from workflow import create_ml_project_template

# 快速創建新專案
project_dir = create_ml_project_template("Customer_Analysis")

# 自動生成：
# Customer_Analysis/
# ├── data/
# ├── notebooks/
# ├── src/
# ├── models/
# ├── results/
# ├── reports/
# └── README.md
```

## 💡 最佳實踐

1. **先用一鍵模式快速測試** - 了解資料的基本特性
2. **檢查資料品質報告** - 識別需要特別處理的問題
3. **嘗試多種演算法** - 不要只用一種方法
4. **關注交叉驗證分數** - 比單次測試更可靠
5. **保存完整結果** - 便於後續分析和比較

## 🔄 更新和擴展

這個工具包設計為可擴展的。你可以：

- 添加新的演算法到 `model_training.py`
- 增加新的評估指標到 `evaluation.py`
- 擴展預處理策略到 `preprocessing.py`
- 創建自定義工作流程

## 📞 支援和回饋

遇到問題？想要新功能？
- 檢查程式碼註解中的詳細說明
- 查看各個模組的 `if __name__ == "__main__"` 部分的測試範例
- 每個函數都有詳細的 docstring 說明

## 🎉 開始你的機器學習之旅

記住：
- **99% 的機器學習問題都可以用這個標準流程解決**
- **先模仿，後理解** - 多用幾次就會了
- **建立肌肉記憶** - 形成固定的操作習慣
- **從簡單開始** - 不要想太複雜

現在就開始吧！選一個資料集，執行一次 `quick_ml_pipeline`，感受機器學習的魅力！ 🚀