"""
分類模型之建立實驗
使用 DNN 和 CNN 進行人流模式分類
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
import sys
from datetime import datetime
warnings.filterwarnings('ignore')

# TensorFlow/Keras
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, Conv2D, MaxPooling2D, Flatten, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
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

log_file = output_dir / f'04_classification_model_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'
sys.stdout = Logger(log_file)

print("=" * 70)
print("分類模型建立實驗")
print("=" * 70)

print("""
【分析題目定義】

題目一：時段分類 (DNN)
- 目標：根據 8 小時的人流量模式，判斷目前是早上、下午還是晚上
- 輸入：連續 8 小時的人流量向量 (1x8)
- 輸出：三個類別 (Morning: 0-8, Afternoon: 8-16, Evening: 16-24)
- 應用場景：自動判斷目前時段，協助智慧化管理

【範例說明】
假設網格 (90, 108) 的人流量為 [10, 15, 30, 45, 60, 80, 90, 85]
這個模式顯示人流量從低逐漸上升，這是典型的早晨模式（通勤時段）
因此分類為 "Morning"

題目二：週間/週末分類 (CNN)
- 目標：根據網格及其周圍的人流分布，判斷是週間還是週末
- 輸入：以選定網格為中心的 3x3 人流矩陣
- 輸出：兩個類別 (Weekday, Weekend)
- 應用場景：根據人流模式自動識別日期類型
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

# 載入選擇的網格
selected_grids = pd.read_csv(output_dir / 'selected_grids_for_prediction.csv')
print(f"選擇的網格: {[(int(r['x']), int(r['y'])) for _, r in selected_grids.iterrows()]}")

# ============================================================
# 任務一：時段分類 (DNN)
# ============================================================
print("\n" + "=" * 70)
print("任務一：時段分類模型 (DNN)")
print("=" * 70)

def create_period_classification_data(df, x, y):
    """建立時段分類資料集"""
    grid_data = df[(df['x'] == x) & (df['y'] == y)]

    # 建立完整的時間序列
    hourly = grid_data.groupby(['d', 'hour']).size().reset_index(name='count')
    full_index = pd.MultiIndex.from_product([range(75), range(24)], names=['d', 'hour'])
    full_df = pd.DataFrame(index=full_index).reset_index()
    result = full_df.merge(hourly, on=['d', 'hour'], how='left')
    result['count'] = result['count'].fillna(0)

    X_data = []
    y_data = []

    for day in range(75):
        day_data = result[result['d'] == day]['count'].values

        # Morning: 0-8
        X_data.append(day_data[0:8])
        y_data.append(0)

        # Afternoon: 8-16
        X_data.append(day_data[8:16])
        y_data.append(1)

        # Evening: 16-24
        X_data.append(day_data[16:24])
        y_data.append(2)

    return np.array(X_data), np.array(y_data)

# 建立資料集
all_X, all_y = [], []
for _, row in selected_grids.iterrows():
    x, y = int(row['x']), int(row['y'])
    X, y_labels = create_period_classification_data(df_valid, x, y)
    all_X.append(X)
    all_y.append(y_labels)
    print(f"Grid ({x}, {y}): {len(X)} 樣本")

X_period = np.vstack(all_X)
y_period = np.concatenate(all_y)

print(f"\n總資料集: {X_period.shape[0]} 樣本, 每樣本 {X_period.shape[1]} 特徵")
print(f"類別分布: Morning={sum(y_period==0)}, Afternoon={sum(y_period==1)}, Evening={sum(y_period==2)}")

# 資料預處理
scaler = StandardScaler()
X_period_scaled = scaler.fit_transform(X_period)

# 分割資料集
X_train, X_test, y_train, y_test = train_test_split(
    X_period_scaled, y_period, test_size=0.2, random_state=42, stratify=y_period
)

# 轉換為 one-hot
y_train_cat = to_categorical(y_train, 3)
y_test_cat = to_categorical(y_test, 3)

print(f"訓練集: {X_train.shape}, 測試集: {X_test.shape}")

# ============================================================
# 步驟 2: 資料品質檢查
# ============================================================
print("\n" + "=" * 70)
print("步驟 2: 資料品質檢查")
print("=" * 70)

# 視覺化各類別的平均模式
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
# 步驟 3: 建立並訓練 DNN 模型
# ============================================================
print("\n" + "=" * 70)
print("步驟 3: 建立並訓練 DNN 模型")
print("=" * 70)

def build_dnn_model(input_dim, hidden_units=[64, 32], dropout=0.3, activation='relu'):
    """建立 DNN 分類模型"""
    model = Sequential()
    model.add(Dense(hidden_units[0], activation=activation, input_shape=(input_dim,)))
    model.add(BatchNormalization())
    model.add(Dropout(dropout))

    for units in hidden_units[1:]:
        model.add(Dense(units, activation=activation))
        model.add(BatchNormalization())
        model.add(Dropout(dropout))

    model.add(Dense(3, activation='softmax'))
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

# 訓練基準模型
model_dnn = build_dnn_model(8, hidden_units=[64, 32])
early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history_dnn = model_dnn.fit(
    X_train, y_train_cat,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=0
)

# 評估
y_pred = model_dnn.predict(X_test, verbose=0)
y_pred_classes = np.argmax(y_pred, axis=1)

print("\n分類報告:")
print(classification_report(y_test, y_pred_classes, target_names=['Morning', 'Afternoon', 'Evening']))

accuracy = accuracy_score(y_test, y_pred_classes)
print(f"測試準確率: {accuracy:.4f}")

# 保存 DNN 模型
print("\n保存 DNN 模型...")
model_dnn.save(models_dir / '04_dnn_period_classifier.keras')
joblib.dump(scaler, models_dir / '04_dnn_scaler.pkl')
print(f"  DNN 模型已保存至: {models_dir / '04_dnn_period_classifier.keras'}")

# 混淆矩陣
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax1 = axes[0]
cm = confusion_matrix(y_test, y_pred_classes)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
            xticklabels=['Morning', 'Afternoon', 'Evening'],
            yticklabels=['Morning', 'Afternoon', 'Evening'])
ax1.set_title('Confusion Matrix - Period Classification')
ax1.set_xlabel('Predicted')
ax1.set_ylabel('Actual')

ax2 = axes[1]
ax2.plot(history_dnn.history['accuracy'], label='Training')
ax2.plot(history_dnn.history['val_accuracy'], label='Validation')
ax2.set_title('Training History - Accuracy')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy')
ax2.legend()

plt.tight_layout()
plt.savefig(output_dir / '04_dnn_results.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# 步驟 4: DNN 參數實驗
# ============================================================
print("\n" + "=" * 70)
print("步驟 4: DNN 參數效能探討")
print("=" * 70)

# 實驗 1: 不同隱藏層結構
print("\n【實驗 1】不同隱藏層結構")
architectures = [
    [32],
    [64, 32],
    [128, 64, 32],
    [256, 128, 64, 32]
]
arch_results = []

for arch in architectures:
    model = build_dnn_model(8, hidden_units=arch)
    model.fit(X_train, y_train_cat, epochs=50, batch_size=32,
              validation_split=0.2, verbose=0)
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    acc = accuracy_score(y_test, y_pred)
    arch_results.append({'architecture': str(arch), 'accuracy': acc})
    print(f"  架構 {arch}: Accuracy={acc:.4f}")

# 實驗 2: 不同激活函數
print("\n【實驗 2】不同激活函數")
activations = ['relu', 'tanh', 'sigmoid', 'elu']
act_results = []

for act in activations:
    model = build_dnn_model(8, hidden_units=[64, 32], activation=act)
    model.fit(X_train, y_train_cat, epochs=50, batch_size=32,
              validation_split=0.2, verbose=0)
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    acc = accuracy_score(y_test, y_pred)
    act_results.append({'activation': act, 'accuracy': acc})
    print(f"  激活函數 {act}: Accuracy={acc:.4f}")

# 實驗 3: 不同 Dropout 比例
print("\n【實驗 3】不同 Dropout 比例")
dropouts = [0.1, 0.2, 0.3, 0.5]
dropout_results = []

for drop in dropouts:
    model = build_dnn_model(8, hidden_units=[64, 32], dropout=drop)
    model.fit(X_train, y_train_cat, epochs=50, batch_size=32,
              validation_split=0.2, verbose=0)
    y_pred = np.argmax(model.predict(X_test, verbose=0), axis=1)
    acc = accuracy_score(y_test, y_pred)
    dropout_results.append({'dropout': drop, 'accuracy': acc})
    print(f"  Dropout {drop}: Accuracy={acc:.4f}")

# ============================================================
# 任務二：週間/週末分類 (CNN)
# ============================================================
print("\n" + "=" * 70)
print("任務二：週間/週末分類模型 (CNN)")
print("=" * 70)

def create_spatial_classification_data(df, center_grids, hour=9):
    """建立空間分類資料集 (3x3 矩陣)"""
    X_data = []
    y_data = []

    for _, row in center_grids.iterrows():
        cx, cy = int(row['x']), int(row['y'])

        for day in range(75):
            # 建立 3x3 矩陣
            matrix = np.zeros((3, 3))

            for dx in range(-1, 2):
                for dy in range(-1, 2):
                    x, y = cx + dx, cy + dy
                    # 統計該位置在該天該小時的人流量
                    count = len(df[(df['x'] == x) & (df['y'] == y) &
                                  (df['d'] == day) & (df['hour'] == hour)])
                    matrix[dy + 1, dx + 1] = count

            X_data.append(matrix)

            # 標籤：週末 (5, 6) 或週間 (0-4)
            weekday = day % 7
            y_data.append(1 if weekday >= 5 else 0)

    return np.array(X_data), np.array(y_data)

print("\n建立 3x3 空間矩陣資料集 (早上9點)...")
X_spatial, y_spatial = create_spatial_classification_data(df_valid, selected_grids, hour=9)
print(f"資料集形狀: X={X_spatial.shape}, y={y_spatial.shape}")
print(f"類別分布: Weekday={sum(y_spatial==0)}, Weekend={sum(y_spatial==1)}")

# Reshape for CNN [samples, height, width, channels]
X_spatial_cnn = X_spatial.reshape(-1, 3, 3, 1)

# 正規化
X_spatial_cnn = X_spatial_cnn / (X_spatial_cnn.max() + 1e-6)

# 分割資料集
X_train_s, X_test_s, y_train_s, y_test_s = train_test_split(
    X_spatial_cnn, y_spatial, test_size=0.2, random_state=42, stratify=y_spatial
)

y_train_s_cat = to_categorical(y_train_s, 2)
y_test_s_cat = to_categorical(y_test_s, 2)

print(f"訓練集: {X_train_s.shape}, 測試集: {X_test_s.shape}")

# 視覺化資料
fig, axes = plt.subplots(2, 5, figsize=(15, 6))

for i in range(5):
    # Weekday samples
    idx = np.where(y_spatial == 0)[0][i]
    axes[0, i].imshow(X_spatial[idx], cmap='YlOrRd')
    axes[0, i].set_title(f'Weekday Sample {i+1}')
    axes[0, i].axis('off')

    # Weekend samples
    idx = np.where(y_spatial == 1)[0][i]
    axes[1, i].imshow(X_spatial[idx], cmap='YlOrRd')
    axes[1, i].set_title(f'Weekend Sample {i+1}')
    axes[1, i].axis('off')

plt.suptitle('3x3 Spatial Pattern Samples')
plt.tight_layout()
plt.savefig(output_dir / '04_spatial_samples.png', dpi=150, bbox_inches='tight')
plt.show()

# 建立 CNN 模型
def build_cnn_model(filters=32, kernel_size=2, dense_units=32, activation='relu'):
    """建立 CNN 分類模型"""
    model = Sequential()
    model.add(Conv2D(filters, (kernel_size, kernel_size), activation=activation,
                     input_shape=(3, 3, 1), padding='same'))
    model.add(BatchNormalization())
    model.add(Flatten())
    model.add(Dense(dense_units, activation=activation))
    model.add(Dropout(0.3))
    model.add(Dense(2, activation='softmax'))
    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])
    return model

# 訓練 CNN 模型
model_cnn = build_cnn_model(filters=32, dense_units=32)
history_cnn = model_cnn.fit(
    X_train_s, y_train_s_cat,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)],
    verbose=0
)

# 評估
y_pred_s = np.argmax(model_cnn.predict(X_test_s, verbose=0), axis=1)
print("\n分類報告:")
print(classification_report(y_test_s, y_pred_s, target_names=['Weekday', 'Weekend']))

accuracy_cnn = accuracy_score(y_test_s, y_pred_s)
print(f"測試準確率: {accuracy_cnn:.4f}")

# 保存 CNN 模型
print("\n保存 CNN 模型...")
model_cnn.save(models_dir / '04_cnn_weekday_classifier.keras')
print(f"  CNN 模型已保存至: {models_dir / '04_cnn_weekday_classifier.keras'}")

# 混淆矩陣
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax1 = axes[0]
cm = confusion_matrix(y_test_s, y_pred_s)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1,
            xticklabels=['Weekday', 'Weekend'],
            yticklabels=['Weekday', 'Weekend'])
ax1.set_title('Confusion Matrix - Weekday/Weekend Classification')
ax1.set_xlabel('Predicted')
ax1.set_ylabel('Actual')

ax2 = axes[1]
ax2.plot(history_cnn.history['accuracy'], label='Training')
ax2.plot(history_cnn.history['val_accuracy'], label='Validation')
ax2.set_title('Training History - Accuracy')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy')
ax2.legend()

plt.tight_layout()
plt.savefig(output_dir / '04_cnn_results.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# 步驟 5: CNN 參數實驗
# ============================================================
print("\n" + "=" * 70)
print("步驟 5: CNN 參數效能探討")
print("=" * 70)

# 實驗 1: 不同 Filter 數量
print("\n【實驗 1】不同 Filter 數量")
filters_list = [16, 32, 64, 128]
filter_results = []

for f in filters_list:
    model = build_cnn_model(filters=f, dense_units=32)
    model.fit(X_train_s, y_train_s_cat, epochs=50, batch_size=32,
              validation_split=0.2, verbose=0)
    y_pred = np.argmax(model.predict(X_test_s, verbose=0), axis=1)
    acc = accuracy_score(y_test_s, y_pred)
    filter_results.append({'filters': f, 'accuracy': acc})
    print(f"  Filters {f}: Accuracy={acc:.4f}")

# 實驗 2: 不同 Dense 層神經元數
print("\n【實驗 2】不同 Dense 層神經元數")
dense_list = [16, 32, 64, 128]
dense_results = []

for d in dense_list:
    model = build_cnn_model(filters=32, dense_units=d)
    model.fit(X_train_s, y_train_s_cat, epochs=50, batch_size=32,
              validation_split=0.2, verbose=0)
    y_pred = np.argmax(model.predict(X_test_s, verbose=0), axis=1)
    acc = accuracy_score(y_test_s, y_pred)
    dense_results.append({'dense_units': d, 'accuracy': acc})
    print(f"  Dense Units {d}: Accuracy={acc:.4f}")

# ============================================================
# 視覺化所有參數實驗結果
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(16, 10))

# DNN 實驗結果
ax1 = axes[0, 0]
arch_df = pd.DataFrame(arch_results)
x = range(len(architectures))
ax1.bar(x, arch_df['accuracy'], alpha=0.7, color='steelblue')
ax1.set_xticks(x)
ax1.set_xticklabels(['[32]', '[64,32]', '[128,64,32]', '[256,128,64,32]'], rotation=15)
ax1.set_xlabel('Architecture')
ax1.set_ylabel('Accuracy')
ax1.set_title('DNN: Effect of Architecture')
ax1.set_ylim([0, 1])

ax2 = axes[0, 1]
act_df = pd.DataFrame(act_results)
x = range(len(activations))
ax2.bar(x, act_df['accuracy'], alpha=0.7, color='coral')
ax2.set_xticks(x)
ax2.set_xticklabels(activations)
ax2.set_xlabel('Activation Function')
ax2.set_ylabel('Accuracy')
ax2.set_title('DNN: Effect of Activation')
ax2.set_ylim([0, 1])

ax3 = axes[0, 2]
drop_df = pd.DataFrame(dropout_results)
x = range(len(dropouts))
ax3.bar(x, drop_df['accuracy'], alpha=0.7, color='green')
ax3.set_xticks(x)
ax3.set_xticklabels(dropouts)
ax3.set_xlabel('Dropout Rate')
ax3.set_ylabel('Accuracy')
ax3.set_title('DNN: Effect of Dropout')
ax3.set_ylim([0, 1])

# CNN 實驗結果
ax4 = axes[1, 0]
filt_df = pd.DataFrame(filter_results)
x = range(len(filters_list))
ax4.bar(x, filt_df['accuracy'], alpha=0.7, color='purple')
ax4.set_xticks(x)
ax4.set_xticklabels(filters_list)
ax4.set_xlabel('Number of Filters')
ax4.set_ylabel('Accuracy')
ax4.set_title('CNN: Effect of Filters')
ax4.set_ylim([0, 1])

ax5 = axes[1, 1]
dens_df = pd.DataFrame(dense_results)
x = range(len(dense_list))
ax5.bar(x, dens_df['accuracy'], alpha=0.7, color='brown')
ax5.set_xticks(x)
ax5.set_xticklabels(dense_list)
ax5.set_xlabel('Dense Units')
ax5.set_ylabel('Accuracy')
ax5.set_title('CNN: Effect of Dense Units')
ax5.set_ylim([0, 1])

# 總結比較
ax6 = axes[1, 2]
summary_data = {
    'Model': ['DNN (Period)', 'CNN (Weekday/Weekend)'],
    'Accuracy': [accuracy, accuracy_cnn]
}
colors = ['steelblue', 'coral']
ax6.bar(summary_data['Model'], summary_data['Accuracy'], color=colors, alpha=0.7)
ax6.set_ylabel('Accuracy')
ax6.set_title('Model Comparison Summary')
ax6.set_ylim([0, 1])

plt.tight_layout()
plt.savefig(output_dir / '04_all_experiments.png', dpi=150, bbox_inches='tight')
plt.show()

# 儲存實驗結果
all_results = {
    'DNN_Period_Classification': {
        'base_accuracy': accuracy,
        'architecture_experiments': arch_results,
        'activation_experiments': act_results,
        'dropout_experiments': dropout_results
    },
    'CNN_Weekday_Classification': {
        'base_accuracy': accuracy_cnn,
        'filter_experiments': filter_results,
        'dense_experiments': dense_results
    }
}

import json
with open(output_dir / '04_classification_results.json', 'w') as f:
    json.dump(all_results, f, indent=2)

print(f"\n實驗結果已儲存至: {output_dir / '04_classification_results.json'}")

print("\n" + "=" * 70)
print("分類模型實驗完成")
print("=" * 70)
print("\n【結論】")
print(f"1. DNN 時段分類模型準確率: {accuracy:.4f}")
print(f"   - 最佳架構: {arch_df.loc[arch_df['accuracy'].idxmax(), 'architecture']}")
print(f"   - 最佳激活函數: {act_df.loc[act_df['accuracy'].idxmax(), 'activation']}")
print(f"2. CNN 週間/週末分類模型準確率: {accuracy_cnn:.4f}")
print(f"   - 最佳 Filter 數: {filt_df.loc[filt_df['accuracy'].idxmax(), 'filters']}")
print(f"   - 最佳 Dense Units: {dens_df.loc[dens_df['accuracy'].idxmax(), 'dense_units']}")
