import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
# --- 新增这两行解决中文乱码 ---
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
# ============ 1. 读取历史数据并训练模型 ============
final_data = pd.read_csv('maize_final_data.csv')
final_data.dropna()

# 记录训练时用到的列顺序（One-Hot 后），保证预测时列对齐
data_ml = pd.get_dummies(final_data, columns=['Country'])
X = data_ml.drop('Yield', axis=1)
y = data_ml['Yield']
feature_cols = X.columns.tolist()          # 关键：保存列名
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
print(f"✅ Historical Model R² = {r2_score(y_test, predictions:=model.predict(X_test)):.4f}")

# 1. Extract Feature Importance
import pandas as pd
import matplotlib.pyplot as plt

# Get importance scores from the trained model
importances = model.feature_importances_
feature_names = X.columns.tolist()

# Create a DataFrame for sorting
importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': importances
}).sort_values('importance', ascending=False)

# Plot Top 15 Features (Figure 1)
top_15 = importance_df.head(15).iloc[::-1] # Reverse order for barh
plt.figure(figsize=(10, 6))
plt.barh(top_15['feature'], top_15['importance'], color='skyblue')
plt.xlabel('Feature Importance Score')
plt.title('Top 15 Drivers of Maize Yield')
plt.show()

# 2. Visualize Marginal Effects (PDP)
from sklearn.inspection import PartialDependenceDisplay

# Plot PDP for Temperature and Rainfall (Figure 2)
fig, ax = plt.subplots(figsize=(12, 5))
PartialDependenceDisplay.from_estimator(
    model,
    X,
    ['Temperature', 'Rainfall'], # The variables we want to analyze
    ax=ax
)
plt.suptitle('Non-linear Effects of Climate on Yield')
plt.tight_layout()
plt.show()