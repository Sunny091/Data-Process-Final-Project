"""
分類模型之建立實驗 (使用 scikit-learn)
適用於沒有安裝 TensorFlow 的環境
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
import sys
from datetime import datetime
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import joblib

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

output_dir = Path('/user_data/1141/one_hit/log')
output_dir.mkdir(exist_ok=True)

models_dir = Path('/user_data/1141/one_hit/models')
models_dir.mkdir(exist_ok=True)

# 設置日誌記錄 - 同時輸出到螢幕和檔案
class Logger:
    def __init__(self, log_file):
        self.terminal = sys.stdout
        self.log = open(log_file, 'w', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

log_file = output_dir / f'04_classification_sklearn_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'
sys.stdout = Logger(log_file)

print("=" * 70)
print("分類模型建立實驗 (scikit-learn 版本)")
print("=" * 70)

print("""
【分析題目定義】

任務一：時段分類
- 目標：根據 8 小時的人流量模式，判斷目前是早上、下午還是晚上
- 輸入：連續 8 小時的人流量向量 (1x8)
- 輸出：三個類別 (Morning: 0-8, Afternoon: 8-16, Evening: 16-24)

【範例說明】
假設網格 (80, 96) 的人流量為 [10, 15, 30, 45, 60, 80, 90, 85]
這個模式顯示人流量從低逐漸上升，這是典型的早晨模式（通勤時段）
因此分類為 "Morning"

任務二：週間/週末分類
- 目標：根據網格及其周圍的人流分布，判斷是週間還是週末
- 輸入：以選定網格為中心的 3x3 人流矩陣 (展平為 1x9 向量)
- 輸出：兩個類別 (Weekday, Weekend)
""")

# ============================================================
# 步驟 1: 載入資料
# ============================================================
print("\n" + "=" * 70)
print("步驟 1: 載入資料")
print("=" * 70)

df = pd.read_csv('/user_data/1141/one_hit/data/CityB Challenge Data.csv')
df_valid = df[(df['x'] != 999) & (df['y'] != 999)].copy()
df_valid['hour'] = df_valid['t'] // 2

selected_grids = pd.read_csv(output_dir / 'selected_grids_for_prediction.csv')
print(f"選擇的網格: {[(int(r['x']), int(r['y'])) for _, r in selected_grids.iterrows()]}")

# ============================================================
# 任務一：時段分類
# ============================================================
print("\n" + "=" * 70)
print("任務一：時段分類模型")
print("=" * 70)

def create_period_classification_data(df, grids_df):
    """建立時段分類資料集 - 優化版"""
    X_data, y_data = [], []

    for _, row in grids_df.iterrows():
        x, y = int(row['x']), int(row['y'])
        grid_data = df[(df['x'] == x) & (df['y'] == y)]

        # 使用 pivot_table 快速建立時間序列
        hourly = grid_data.groupby(['d', 'hour']).size().unstack(fill_value=0)
        # 確保所有小時都存在
        for h in range(24):
            if h not in hourly.columns:
                hourly[h] = 0
        hourly = hourly.reindex(columns=range(24), fill_value=0)

        for day in range(75):
            if day in hourly.index:
                day_data = hourly.loc[day].values
            else:
                day_data = np.zeros(24)

            X_data.append(day_data[0:8])   # Morning
            y_data.append(0)
            X_data.append(day_data[8:16])  # Afternoon
            y_data.append(1)
            X_data.append(day_data[16:24]) # Evening
            y_data.append(2)

    return np.array(X_data), np.array(y_data)

X_period, y_period = create_period_classification_data(df_valid, selected_grids)
print(f"\n總資料集: {X_period.shape[0]} 樣本, 每樣本 {X_period.shape[1]} 特徵")
print(f"類別分布: Morning={sum(y_period==0)}, Afternoon={sum(y_period==1)}, Evening={sum(y_period==2)}")

# 資料預處理
scaler = StandardScaler()
X_period_scaled = scaler.fit_transform(X_period)

X_train, X_test, y_train, y_test = train_test_split(
    X_period_scaled, y_period, test_size=0.2, random_state=42, stratify=y_period
)
print(f"訓練集: {X_train.shape}, 測試集: {X_test.shape}")

# ============================================================
# 步驟 2: 視覺化各類別模式
# ============================================================
print("\n" + "=" * 70)
print("步驟 2: 視覺化各類別模式")
print("=" * 70)

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
period_names = ['Morning (0-8)', 'Afternoon (8-16)', 'Evening (16-24)']

for i, name in enumerate(period_names):
    ax = axes[i]
    class_data = X_period[y_period == i]
    mean_pattern = class_data.mean(axis=0)
    std_pattern = class_data.std(axis=0)

    ax.bar(range(8), mean_pattern, alpha=0.7, color=['steelblue', 'coral', 'green'][i])
    ax.errorbar(range(8), mean_pattern, yerr=std_pattern, fmt='none', color='black', capsize=3)
    ax.set_title(f'{name} Average Pattern')
    ax.set_xlabel('Hour within Period')
    ax.set_ylabel('Traffic Count')
    ax.set_xticks(range(8))

plt.tight_layout()
plt.savefig(output_dir / '04_period_patterns.png', dpi=150, bbox_inches='tight')
plt.show()
print("各時段平均人流模式已視覺化")

# ============================================================
# 步驟 3: 訓練多種分類模型
# ============================================================
print("\n" + "=" * 70)
print("步驟 3: 訓練時段分類模型")
print("=" * 70)

classifiers = {
    'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'GradientBoosting': GradientBoostingClassifier(n_estimators=50, random_state=42),
    'MLP': MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, random_state=42)
}

period_results = {}

for name, clf in classifiers.items():
    print(f"訓練 {name}...")
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    period_results[name] = {'model': clf, 'y_pred': y_pred, 'accuracy': acc}
    print(f"  {name}: Accuracy = {acc:.4f}")

# 找出最佳模型
best_clf_name = max(period_results.items(), key=lambda x: x[1]['accuracy'])[0]
best_result = period_results[best_clf_name]

print(f"\n最佳模型: {best_clf_name}")
print("\n分類報告:")
print(classification_report(y_test, best_result['y_pred'], target_names=['Morning', 'Afternoon', 'Evening']))

# 保存時段分類模型
print("\n保存時段分類模型...")
for name, result in period_results.items():
    model_path = models_dir / f'04_sklearn_period_{name.lower()}.pkl'
    joblib.dump(result['model'], model_path)
    print(f"  已保存 {name} 至: {model_path}")
joblib.dump(scaler, models_dir / '04_sklearn_period_scaler.pkl')
print(f"  已保存 scaler 至: {models_dir / '04_sklearn_period_scaler.pkl'}")

# 混淆矩陣
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax1 = axes[0]
cm = confusion_matrix(y_test, best_result['y_pred'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
            xticklabels=['Morning', 'Afternoon', 'Evening'],
            yticklabels=['Morning', 'Afternoon', 'Evening'])
ax1.set_title(f'Confusion Matrix - {best_clf_name}')
ax1.set_xlabel('Predicted')
ax1.set_ylabel('Actual')

# 模型比較
ax2 = axes[1]
model_names = list(period_results.keys())
accuracies = [period_results[m]['accuracy'] for m in model_names]
colors = ['steelblue', 'coral', 'green']
ax2.bar(model_names, accuracies, color=colors, alpha=0.7)
ax2.set_ylabel('Accuracy')
ax2.set_title('Model Comparison - Period Classification')
ax2.set_ylim([0, 1])
ax2.tick_params(axis='x', rotation=15)

plt.tight_layout()
plt.savefig(output_dir / '04_period_classification_results.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# 步驟 4: 參數實驗 - 時段分類
# ============================================================
print("\n" + "=" * 70)
print("步驟 4: 時段分類參數實驗")
print("=" * 70)

# 實驗 1: MLP 不同隱藏層結構
print("\n【實驗 1】MLP 不同隱藏層結構")
architectures = [(32,), (64, 32), (128, 64, 32)]
arch_results = []

for arch in architectures:
    clf = MLPClassifier(hidden_layer_sizes=arch, max_iter=300, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    arch_results.append({'architecture': str(arch), 'accuracy': acc})
    print(f"  架構 {arch}: Accuracy={acc:.4f}")

# 實驗 2: MLP 不同激活函數
print("\n【實驗 2】MLP 不同激活函數")
activations = ['relu', 'tanh', 'logistic']
act_results = []

for act in activations:
    clf = MLPClassifier(hidden_layer_sizes=(64, 32), activation=act, max_iter=300, random_state=42)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    act_results.append({'activation': act, 'accuracy': acc})
    print(f"  激活函數 {act}: Accuracy={acc:.4f}")

# 實驗 3: RandomForest 不同樹數量
print("\n【實驗 3】RandomForest 不同樹數量")
n_estimators_list = [50, 100, 200]
forest_results = []

for n_est in n_estimators_list:
    clf = RandomForestClassifier(n_estimators=n_est, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    forest_results.append({'n_estimators': n_est, 'accuracy': acc})
    print(f"  樹數量 {n_est}: Accuracy={acc:.4f}")

# ============================================================
# 任務二：週間/週末分類
# ============================================================
print("\n" + "=" * 70)
print("任務二：週間/週末分類模型")
print("=" * 70)

def create_spatial_classification_data_fast(df, center_grids, hour=9):
    """建立空間分類資料集 - 快速版"""
    # 預先過濾並建立查找表
    filtered = df[df['hour'] == hour].copy()
    grouped = filtered.groupby(['d', 'x', 'y']).size().reset_index(name='count')

    # 建立查找字典
    lookup = {}
    for _, row in grouped.iterrows():
        key = (row['d'], row['x'], row['y'])
        lookup[key] = row['count']

    X_data, y_data = [], []

    for _, row in center_grids.iterrows():
        cx, cy = int(row['x']), int(row['y'])

        for day in range(75):
            matrix = []
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    x, y = cx + dx, cy + dy
                    count = lookup.get((day, x, y), 0)
                    matrix.append(count)

            X_data.append(matrix)
            weekday = day % 7
            y_data.append(1 if weekday >= 5 else 0)

    return np.array(X_data), np.array(y_data)

print("\n建立 3x3 空間矩陣資料集 (早上9點)...")
X_spatial, y_spatial = create_spatial_classification_data_fast(df_valid, selected_grids, hour=9)
print(f"資料集形狀: X={X_spatial.shape}, y={y_spatial.shape}")
print(f"類別分布: Weekday={sum(y_spatial==0)}, Weekend={sum(y_spatial==1)}")

# 正規化
scaler_s = StandardScaler()
X_spatial_scaled = scaler_s.fit_transform(X_spatial)

X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X_spatial_scaled, y_spatial, test_size=0.2, random_state=42, stratify=y_spatial
)
print(f"訓練集: {X_train_s.shape}, 測試集: {X_test_s.shape}")

# 視覺化樣本
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
for i in range(5):
    idx = np.where(y_spatial == 0)[0][i]
    matrix = X_spatial[idx].reshape(3, 3)
    axes[0, i].imshow(matrix, cmap='YlOrRd')
    axes[0, i].set_title(f'Weekday Sample {i+1}')
    axes[0, i].axis('off')

    idx = np.where(y_spatial == 1)[0][i]
    matrix = X_spatial[idx].reshape(3, 3)
    axes[1, i].imshow(matrix, cmap='YlOrRd')
    axes[1, i].set_title(f'Weekend Sample {i+1}')
    axes[1, i].axis('off')

plt.suptitle('3x3 Spatial Pattern Samples')
plt.tight_layout()
plt.savefig(output_dir / '04_spatial_samples.png', dpi=150, bbox_inches='tight')
plt.show()

# 訓練模型
print("\n訓練週間/週末分類模型...")
spatial_results = {}

for name, clf in classifiers.items():
    print(f"訓練 {name}...")
    clf_clone = type(clf)(**clf.get_params())
    clf_clone.fit(X_train_s, y_train_s)
    y_pred = clf_clone.predict(X_test_s)
    acc = accuracy_score(y_test_s, y_pred)
    spatial_results[name] = {'model': clf_clone, 'y_pred': y_pred, 'accuracy': acc}
    print(f"  {name}: Accuracy = {acc:.4f}")

# 找出最佳模型
best_spatial_name = max(spatial_results.items(), key=lambda x: x[1]['accuracy'])[0]
best_spatial_result = spatial_results[best_spatial_name]

print(f"\n最佳模型: {best_spatial_name}")
print("\n分類報告:")
print(classification_report(y_test_s, best_spatial_result['y_pred'], target_names=['Weekday', 'Weekend']))

# 保存週間/週末分類模型
print("\n保存週間/週末分類模型...")
for name, result in spatial_results.items():
    model_path = models_dir / f'04_sklearn_weekday_{name.lower()}.pkl'
    joblib.dump(result['model'], model_path)
    print(f"  已保存 {name} 至: {model_path}")
joblib.dump(scaler_s, models_dir / '04_sklearn_weekday_scaler.pkl')
print(f"  已保存 scaler 至: {models_dir / '04_sklearn_weekday_scaler.pkl'}")

# 混淆矩陣
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax1 = axes[0]
cm = confusion_matrix(y_test_s, best_spatial_result['y_pred'])
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
            xticklabels=['Weekday', 'Weekend'],
            yticklabels=['Weekday', 'Weekend'])
ax1.set_title(f'Confusion Matrix - {best_spatial_name}')
ax1.set_xlabel('Predicted')
ax1.set_ylabel('Actual')

ax2 = axes[1]
model_names = list(spatial_results.keys())
accuracies = [spatial_results[m]['accuracy'] for m in model_names]
ax2.bar(model_names, accuracies, color=['steelblue', 'coral', 'green'], alpha=0.7)
ax2.set_ylabel('Accuracy')
ax2.set_title('Model Comparison - Weekday/Weekend')
ax2.set_ylim([0, 1])
ax2.tick_params(axis='x', rotation=15)

plt.tight_layout()
plt.savefig(output_dir / '04_spatial_classification_results.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# 步驟 5: 參數實驗 - 週間/週末分類
# ============================================================
print("\n" + "=" * 70)
print("步驟 5: 週間/週末分類參數實驗")
print("=" * 70)

# 實驗: 不同時間點
print("\n【實驗】不同時間點對分類準確率的影響")
hours = [6, 9, 12, 18]
hour_results = []

for h in hours:
    print(f"  處理時間 {h}:00...")
    X_h, y_h = create_spatial_classification_data_fast(df_valid, selected_grids, hour=h)
    X_h_scaled = StandardScaler().fit_transform(X_h)
    X_tr, X_te, y_tr, y_te = train_test_split(X_h_scaled, y_h, test_size=0.2, random_state=42, stratify=y_h)

    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    y_pred = clf.predict(X_te)
    acc = accuracy_score(y_te, y_pred)
    hour_results.append({'hour': h, 'accuracy': acc})
    print(f"    時間 {h}:00 : Accuracy={acc:.4f}")

# ============================================================
# 視覺化所有參數實驗
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# MLP 架構
ax1 = axes[0, 0]
arch_df = pd.DataFrame(arch_results)
ax1.bar(range(len(architectures)), arch_df['accuracy'], alpha=0.7, color='steelblue')
ax1.set_xticks(range(len(architectures)))
ax1.set_xticklabels(['(32)', '(64,32)', '(128,64,32)'], rotation=15)
ax1.set_xlabel('Architecture')
ax1.set_ylabel('Accuracy')
ax1.set_title('MLP: Effect of Architecture')
ax1.set_ylim([0, 1])

# 激活函數
ax2 = axes[0, 1]
act_df = pd.DataFrame(act_results)
ax2.bar(range(len(activations)), act_df['accuracy'], alpha=0.7, color='coral')
ax2.set_xticks(range(len(activations)))
ax2.set_xticklabels(activations)
ax2.set_xlabel('Activation Function')
ax2.set_ylabel('Accuracy')
ax2.set_title('MLP: Effect of Activation')
ax2.set_ylim([0, 1])

# RandomForest 樹數量
ax3 = axes[1, 0]
forest_df = pd.DataFrame(forest_results)
ax3.bar(range(len(n_estimators_list)), forest_df['accuracy'], alpha=0.7, color='green')
ax3.set_xticks(range(len(n_estimators_list)))
ax3.set_xticklabels(n_estimators_list)
ax3.set_xlabel('Number of Trees')
ax3.set_ylabel('Accuracy')
ax3.set_title('RandomForest: Effect of n_estimators')
ax3.set_ylim([0, 1])

# 時間點影響
ax4 = axes[1, 1]
hour_df = pd.DataFrame(hour_results)
ax4.bar(range(len(hours)), hour_df['accuracy'], alpha=0.7, color='purple')
ax4.set_xticks(range(len(hours)))
ax4.set_xticklabels([f'{h}:00' for h in hours])
ax4.set_xlabel('Hour of Day')
ax4.set_ylabel('Accuracy')
ax4.set_title('Weekday/Weekend: Effect of Time')
ax4.set_ylim([0, 1])

plt.tight_layout()
plt.savefig(output_dir / '04_all_experiments.png', dpi=150, bbox_inches='tight')
plt.show()

# 儲存結果
import json
all_results = {
    'Period_Classification': {
        'best_model': best_clf_name,
        'best_accuracy': float(period_results[best_clf_name]['accuracy']),
        'model_comparison': {k: float(v['accuracy']) for k, v in period_results.items()}
    },
    'Weekday_Classification': {
        'best_model': best_spatial_name,
        'best_accuracy': float(spatial_results[best_spatial_name]['accuracy']),
        'model_comparison': {k: float(v['accuracy']) for k, v in spatial_results.items()}
    }
}

with open(output_dir / '04_classification_results.json', 'w') as f:
    json.dump(all_results, f, indent=2)

print("\n" + "=" * 70)
print("分類模型實驗完成")
print("=" * 70)
print("\n【結論】")
print(f"1. 時段分類:")
print(f"   - 最佳模型: {best_clf_name}, Accuracy={period_results[best_clf_name]['accuracy']:.4f}")
print(f"   - 最佳 MLP 架構: {arch_df.loc[arch_df['accuracy'].idxmax(), 'architecture']}")
print(f"   - 最佳激活函數: {act_df.loc[act_df['accuracy'].idxmax(), 'activation']}")
print(f"2. 週間/週末分類:")
print(f"   - 最佳模型: {best_spatial_name}, Accuracy={spatial_results[best_spatial_name]['accuracy']:.4f}")
print(f"   - 最佳分類時間點: {hour_df.loc[hour_df['accuracy'].idxmax(), 'hour']}:00")
