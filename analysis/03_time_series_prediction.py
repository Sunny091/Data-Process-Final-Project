"""
時間序列預測模型之建立實驗
使用 LSTM 進行人流量預測
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
import sys
import re
from datetime import datetime
warnings.filterwarnings('ignore')

# TensorFlow/Keras
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, GRU, SimpleRNN
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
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

log_file = output_dir / f'03_time_series_prediction_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'
sys.stdout = Logger(log_file)

print("=" * 70)
print("時間序列預測模型實驗")
print("=" * 70)

print("""
【分析題目定義】
本實驗的目標是：預測某網格在未來時段的人流量

【題目範例說明】
假設我們選擇網格 (90, 108)，該網格可能是商業區或交通樞紐。
我們希望根據過去 24 小時的人流資料，預測未來 1 小時的人流量。

這個預測結果可以用於：
1. 商場管理者安排人力
2. 交通管理部門疏導交通
3. 緊急應變單位預防擁擠事故

【資料說明】
- 輸入：過去 24 小時的人流量序列
- 輸出：未來 1 小時的人流量預測值
- 訓練資料：前 60 天
- 測試資料：後 15 天
""")

# ============================================================
# 步驟 1: 載入資料並產生時間序列
# ============================================================
print("\n" + "=" * 70)
print("步驟 1: 載入資料並產生時間序列")
print("=" * 70)

# 載入資料
df = pd.read_csv('/user_data/1141/one_hit/data/CityB Challenge Data.csv')
df_valid = df[(df['x'] != 999) & (df['y'] != 999)].copy()
df_valid['hour'] = df_valid['t'] // 2

# 載入選擇的網格
selected_grids = pd.read_csv(output_dir / 'selected_grids_for_prediction.csv')
print(f"選擇的網格: {[(int(r['x']), int(r['y'])) for _, r in selected_grids.iterrows()]}")

def create_hourly_series(df, x, y):
    """建立某網格的完整小時級時間序列"""
    grid_data = df[(df['x'] == x) & (df['y'] == y)]
    hourly = grid_data.groupby(['d', 'hour']).size().reset_index(name='count')

    # 建立完整索引
    full_index = pd.MultiIndex.from_product([range(75), range(24)], names=['d', 'hour'])
    full_df = pd.DataFrame(index=full_index).reset_index()
    result = full_df.merge(hourly, on=['d', 'hour'], how='left')
    result['count'] = result['count'].fillna(0)

    return result['count'].values

# 建立各網格的時間序列
all_series = {}
for _, row in selected_grids.iterrows():
    x, y = int(row['x']), int(row['y'])
    series = create_hourly_series(df_valid, x, y)
    all_series[(x, y)] = series
    print(f"網格 ({x}, {y}): 時間序列長度 = {len(series)}")

# ============================================================
# 步驟 2: 資料缺陷檢查與補強
# ============================================================
print("\n" + "=" * 70)
print("步驟 2: 資料缺陷檢查與補強")
print("=" * 70)

def check_and_fix_data(series, grid_name):
    """檢查並修補資料缺陷"""
    print(f"\n{grid_name} 資料檢查:")

    # 1. 檢查缺失值
    missing_ratio = np.sum(np.isnan(series)) / len(series)
    print(f"  - 缺失值比例: {missing_ratio*100:.2f}%")

    # 2. 檢查零值比例
    zero_ratio = np.sum(series == 0) / len(series)
    print(f"  - 零值比例: {zero_ratio*100:.2f}%")

    # 3. 檢查異常值 (使用 IQR 方法)
    Q1 = np.percentile(series, 25)
    Q3 = np.percentile(series, 75)
    IQR = Q3 - Q1
    outlier_mask = (series < Q1 - 1.5*IQR) | (series > Q3 + 1.5*IQR)
    outlier_ratio = np.sum(outlier_mask) / len(series)
    print(f"  - 異常值比例 (IQR方法): {outlier_ratio*100:.2f}%")

    # 4. 檢查趨勢和季節性
    daily_means = series.reshape(-1, 24).mean(axis=1)
    trend_slope = np.polyfit(range(len(daily_means)), daily_means, 1)[0]
    print(f"  - 趨勢斜率: {trend_slope:.4f}")

    # 補強：對異常值進行處理 (使用移動平均替換)
    series_fixed = series.copy()
    if outlier_ratio > 0.01:  # 如果異常值超過 1%
        window = 5
        for i in np.where(outlier_mask)[0]:
            start = max(0, i - window)
            end = min(len(series), i + window + 1)
            neighbors = [s for j, s in enumerate(series[start:end])
                        if not outlier_mask[start + j]]
            if neighbors:
                series_fixed[i] = np.mean(neighbors)
        print(f"  - 已處理 {np.sum(outlier_mask)} 個異常值")

    return series_fixed

# 檢查並修補各網格資料
fixed_series = {}
for grid, series in all_series.items():
    fixed_series[grid] = check_and_fix_data(series, f"Grid {grid}")

# 視覺化資料檢查結果
fig, axes = plt.subplots(3, 3, figsize=(15, 12))

for i, (grid, series) in enumerate(fixed_series.items()):
    row = i

    # 原始時間序列
    ax1 = axes[row, 0]
    ax1.plot(series, linewidth=0.5)
    ax1.set_title(f'Grid {grid} - Time Series')
    ax1.set_xlabel('Hour')
    ax1.set_ylabel('Count')

    # 分布圖
    ax2 = axes[row, 1]
    ax2.hist(series, bins=30, alpha=0.7, edgecolor='black')
    ax2.set_title(f'Grid {grid} - Distribution')
    ax2.set_xlabel('Count')
    ax2.set_ylabel('Frequency')

    # 自相關圖
    ax3 = axes[row, 2]
    lags = 48
    autocorr = np.correlate(series - np.mean(series), series - np.mean(series), mode='full')
    autocorr = autocorr[len(autocorr)//2:len(autocorr)//2 + lags]
    autocorr = autocorr / autocorr[0]
    ax3.bar(range(lags), autocorr, alpha=0.7)
    ax3.set_title(f'Grid {grid} - Autocorrelation')
    ax3.set_xlabel('Lag (hours)')
    ax3.set_ylabel('Correlation')
    ax3.axhline(y=0.05, color='r', linestyle='--', alpha=0.5)
    ax3.axhline(y=-0.05, color='r', linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig(output_dir / '03_data_quality_check.png', dpi=150, bbox_inches='tight')
plt.show()
print(f"\n資料品質檢查圖已儲存")

# ============================================================
# 步驟 3: 建立預測資料集
# ============================================================
print("\n" + "=" * 70)
print("步驟 3: 建立預測資料集")
print("=" * 70)

def create_sequences(data, seq_length, pred_length=1):
    """建立輸入序列和目標值"""
    X, y = [], []
    for i in range(len(data) - seq_length - pred_length + 1):
        X.append(data[i:i+seq_length])
        y.append(data[i+seq_length:i+seq_length+pred_length])
    return np.array(X), np.array(y)

# 參數設定
SEQ_LENGTH = 24  # 使用過去 24 小時
PRED_LENGTH = 1  # 預測未來 1 小時
TRAIN_DAYS = 60
TEST_DAYS = 15
TRAIN_HOURS = TRAIN_DAYS * 24
TEST_HOURS = TEST_DAYS * 24

# 準備各網格的資料集
datasets = {}
scalers = {}

for grid, series in fixed_series.items():
    # 正規化
    scaler = MinMaxScaler()
    series_scaled = scaler.fit_transform(series.reshape(-1, 1)).flatten()
    scalers[grid] = scaler

    # 分割訓練測試集
    train_data = series_scaled[:TRAIN_HOURS]
    test_data = series_scaled[TRAIN_HOURS - SEQ_LENGTH:]  # 保留一些歷史給測試

    # 建立序列
    X_train, y_train = create_sequences(train_data, SEQ_LENGTH, PRED_LENGTH)
    X_test, y_test = create_sequences(test_data, SEQ_LENGTH, PRED_LENGTH)

    # Reshape for LSTM [samples, timesteps, features]
    X_train = X_train.reshape(-1, SEQ_LENGTH, 1)
    X_test = X_test.reshape(-1, SEQ_LENGTH, 1)
    y_train = y_train.reshape(-1, PRED_LENGTH)
    y_test = y_test.reshape(-1, PRED_LENGTH)

    datasets[grid] = {
        'X_train': X_train,
        'y_train': y_train,
        'X_test': X_test,
        'y_test': y_test
    }

    print(f"Grid {grid}:")
    print(f"  訓練集: X={X_train.shape}, y={y_train.shape}")
    print(f"  測試集: X={X_test.shape}, y={y_test.shape}")

# ============================================================
# 步驟 4: 建立並訓練 LSTM 模型
# ============================================================
print("\n" + "=" * 70)
print("步驟 4: 建立並訓練 LSTM 模型")
print("=" * 70)

def build_lstm_model(seq_length, units=64, layers=2, dropout=0.2, activation='tanh'):
    """建立 LSTM 模型"""
    model = Sequential()

    for i in range(layers):
        return_seq = (i < layers - 1)
        if i == 0:
            model.add(LSTM(units, activation=activation, return_sequences=return_seq,
                          input_shape=(seq_length, 1)))
        else:
            model.add(LSTM(units, activation=activation, return_sequences=return_seq))
        model.add(Dropout(dropout))

    model.add(Dense(1))
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    return model

# 訓練基準模型
print("\n訓練基準 LSTM 模型...")
base_results = {}

for grid, data in datasets.items():
    print(f"\n訓練 Grid {grid}...")

    model = build_lstm_model(SEQ_LENGTH, units=64, layers=2, dropout=0.2)

    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=0.0001)

    history = model.fit(
        data['X_train'], data['y_train'],
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stop, reduce_lr],
        verbose=0
    )

    # 預測
    y_pred = model.predict(data['X_test'], verbose=0)

    # 反正規化
    y_test_orig = scalers[grid].inverse_transform(data['y_test'].reshape(-1, 1)).flatten()
    y_pred_orig = scalers[grid].inverse_transform(y_pred.reshape(-1, 1)).flatten()

    # 計算指標
    mse = mean_squared_error(y_test_orig, y_pred_orig)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test_orig, y_pred_orig)
    r2 = r2_score(y_test_orig, y_pred_orig)

    base_results[grid] = {
        'model': model,
        'history': history,
        'y_test': y_test_orig,
        'y_pred': y_pred_orig,
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'r2': r2
    }

    print(f"  RMSE: {rmse:.4f}, MAE: {mae:.4f}, R2: {r2:.4f}")

# 保存模型
print("\n保存模型...")
for grid, result in base_results.items():
    grid_str = f"{grid[0]}_{grid[1]}"
    model_path = models_dir / f'03_lstm_grid_{grid_str}.keras'
    result['model'].save(model_path)
    print(f"  已保存 Grid {grid} 模型至: {model_path}")

# 保存 scalers
scalers_path = models_dir / '03_lstm_scalers.pkl'
joblib.dump(scalers, scalers_path)
print(f"  已保存 scalers 至: {scalers_path}")

# 視覺化預測結果
fig, axes = plt.subplots(3, 2, figsize=(16, 12))

for i, (grid, result) in enumerate(base_results.items()):
    # 預測 vs 實際
    ax1 = axes[i, 0]
    ax1.plot(result['y_test'][:200], label='Actual', alpha=0.8)
    ax1.plot(result['y_pred'][:200], label='Predicted', alpha=0.8)
    ax1.set_title(f'Grid {grid} - Prediction vs Actual')
    ax1.set_xlabel('Time (hours)')
    ax1.set_ylabel('Traffic Count')
    ax1.legend()

    # 訓練歷史
    ax2 = axes[i, 1]
    ax2.plot(result['history'].history['loss'], label='Training Loss')
    ax2.plot(result['history'].history['val_loss'], label='Validation Loss')
    ax2.set_title(f'Grid {grid} - Training History')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss (MSE)')
    ax2.legend()

plt.tight_layout()
plt.savefig(output_dir / '03_lstm_base_results.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# 步驟 5: 參數效能探討實驗
# ============================================================
print("\n" + "=" * 70)
print("步驟 5: 參數效能探討實驗")
print("=" * 70)

# 選擇一個網格進行參數實驗
experiment_grid = list(datasets.keys())[0]
exp_data = datasets[experiment_grid]

print(f"\n使用 Grid {experiment_grid} 進行參數實驗")

# 實驗 1: 不同序列長度
print("\n【實驗 1】不同輸入序列長度")
seq_lengths = [6, 12, 24, 48]
seq_results = []

for seq_len in seq_lengths:
    # 重新建立資料集
    series = fixed_series[experiment_grid]
    scaler = MinMaxScaler()
    series_scaled = scaler.fit_transform(series.reshape(-1, 1)).flatten()

    train_data = series_scaled[:TRAIN_HOURS]
    test_data = series_scaled[TRAIN_HOURS - seq_len:]

    X_train, y_train = create_sequences(train_data, seq_len, PRED_LENGTH)
    X_test, y_test = create_sequences(test_data, seq_len, PRED_LENGTH)
    X_train = X_train.reshape(-1, seq_len, 1)
    X_test = X_test.reshape(-1, seq_len, 1)

    model = build_lstm_model(seq_len, units=64, layers=2)
    model.fit(X_train, y_train, epochs=30, batch_size=32, validation_split=0.2, verbose=0)

    y_pred = model.predict(X_test, verbose=0)
    y_test_orig = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    y_pred_orig = scaler.inverse_transform(y_pred.reshape(-1, 1)).flatten()

    rmse = np.sqrt(mean_squared_error(y_test_orig, y_pred_orig))
    mae = mean_absolute_error(y_test_orig, y_pred_orig)

    seq_results.append({'seq_length': seq_len, 'rmse': rmse, 'mae': mae})
    print(f"  序列長度 {seq_len}: RMSE={rmse:.4f}, MAE={mae:.4f}")

# 實驗 2: 不同神經元數量
print("\n【實驗 2】不同神經元數量")
units_list = [32, 64, 128, 256]
units_results = []

for units in units_list:
    model = build_lstm_model(SEQ_LENGTH, units=units, layers=2)
    model.fit(exp_data['X_train'], exp_data['y_train'],
              epochs=30, batch_size=32, validation_split=0.2, verbose=0)

    y_pred = model.predict(exp_data['X_test'], verbose=0)
    y_test_orig = scalers[experiment_grid].inverse_transform(exp_data['y_test'].reshape(-1, 1)).flatten()
    y_pred_orig = scalers[experiment_grid].inverse_transform(y_pred.reshape(-1, 1)).flatten()

    rmse = np.sqrt(mean_squared_error(y_test_orig, y_pred_orig))
    mae = mean_absolute_error(y_test_orig, y_pred_orig)

    units_results.append({'units': units, 'rmse': rmse, 'mae': mae})
    print(f"  神經元數量 {units}: RMSE={rmse:.4f}, MAE={mae:.4f}")

# 實驗 3: 不同層數
print("\n【實驗 3】不同模型層數")
layers_list = [1, 2, 3, 4]
layers_results = []

for n_layers in layers_list:
    model = build_lstm_model(SEQ_LENGTH, units=64, layers=n_layers)
    model.fit(exp_data['X_train'], exp_data['y_train'],
              epochs=30, batch_size=32, validation_split=0.2, verbose=0)

    y_pred = model.predict(exp_data['X_test'], verbose=0)
    y_test_orig = scalers[experiment_grid].inverse_transform(exp_data['y_test'].reshape(-1, 1)).flatten()
    y_pred_orig = scalers[experiment_grid].inverse_transform(y_pred.reshape(-1, 1)).flatten()

    rmse = np.sqrt(mean_squared_error(y_test_orig, y_pred_orig))
    mae = mean_absolute_error(y_test_orig, y_pred_orig)

    layers_results.append({'layers': n_layers, 'rmse': rmse, 'mae': mae})
    print(f"  模型層數 {n_layers}: RMSE={rmse:.4f}, MAE={mae:.4f}")

# 實驗 4: 不同激活函數
print("\n【實驗 4】不同激活函數")
activations = ['tanh', 'relu', 'sigmoid']
activation_results = []

for act in activations:
    model = build_lstm_model(SEQ_LENGTH, units=64, layers=2, activation=act)
    model.fit(exp_data['X_train'], exp_data['y_train'],
              epochs=30, batch_size=32, validation_split=0.2, verbose=0)

    y_pred = model.predict(exp_data['X_test'], verbose=0)
    y_test_orig = scalers[experiment_grid].inverse_transform(exp_data['y_test'].reshape(-1, 1)).flatten()
    y_pred_orig = scalers[experiment_grid].inverse_transform(y_pred.reshape(-1, 1)).flatten()

    rmse = np.sqrt(mean_squared_error(y_test_orig, y_pred_orig))
    mae = mean_absolute_error(y_test_orig, y_pred_orig)

    activation_results.append({'activation': act, 'rmse': rmse, 'mae': mae})
    print(f"  激活函數 {act}: RMSE={rmse:.4f}, MAE={mae:.4f}")

# 視覺化參數實驗結果
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 序列長度
ax1 = axes[0, 0]
seq_df = pd.DataFrame(seq_results)
x = range(len(seq_lengths))
ax1.bar(x, seq_df['rmse'], alpha=0.7, color='steelblue')
ax1.set_xticks(x)
ax1.set_xticklabels(seq_lengths)
ax1.set_xlabel('Sequence Length (hours)')
ax1.set_ylabel('RMSE')
ax1.set_title('Effect of Sequence Length on RMSE')

# 神經元數量
ax2 = axes[0, 1]
units_df = pd.DataFrame(units_results)
x = range(len(units_list))
ax2.bar(x, units_df['rmse'], alpha=0.7, color='coral')
ax2.set_xticks(x)
ax2.set_xticklabels(units_list)
ax2.set_xlabel('Number of Units')
ax2.set_ylabel('RMSE')
ax2.set_title('Effect of LSTM Units on RMSE')

# 層數
ax3 = axes[1, 0]
layers_df = pd.DataFrame(layers_results)
x = range(len(layers_list))
ax3.bar(x, layers_df['rmse'], alpha=0.7, color='green')
ax3.set_xticks(x)
ax3.set_xticklabels(layers_list)
ax3.set_xlabel('Number of Layers')
ax3.set_ylabel('RMSE')
ax3.set_title('Effect of Number of Layers on RMSE')

# 激活函數
ax4 = axes[1, 1]
act_df = pd.DataFrame(activation_results)
x = range(len(activations))
ax4.bar(x, act_df['rmse'], alpha=0.7, color='purple')
ax4.set_xticks(x)
ax4.set_xticklabels(activations)
ax4.set_xlabel('Activation Function')
ax4.set_ylabel('RMSE')
ax4.set_title('Effect of Activation Function on RMSE')

plt.tight_layout()
plt.savefig(output_dir / '03_parameter_experiments.png', dpi=150, bbox_inches='tight')
plt.show()

# 儲存實驗結果
experiment_summary = pd.DataFrame({
    'Experiment': ['Sequence Length', 'LSTM Units', 'Number of Layers', 'Activation Function'],
    'Best_Value': [
        seq_df.loc[seq_df['rmse'].idxmin(), 'seq_length'],
        units_df.loc[units_df['rmse'].idxmin(), 'units'],
        layers_df.loc[layers_df['rmse'].idxmin(), 'layers'],
        act_df.loc[act_df['rmse'].idxmin(), 'activation']
    ],
    'Best_RMSE': [
        seq_df['rmse'].min(),
        units_df['rmse'].min(),
        layers_df['rmse'].min(),
        act_df['rmse'].min()
    ]
})

experiment_summary.to_csv(output_dir / '03_experiment_summary.csv', index=False)
print(f"\n實驗結果已儲存")

print("\n" + "=" * 70)
print("時間序列預測模型實驗完成")
print("=" * 70)
print("\n【結論】")
for _, row in experiment_summary.iterrows():
    print(f"- {row['Experiment']}: 最佳值 = {row['Best_Value']}, RMSE = {row['Best_RMSE']:.4f}")

print(f"\n日誌檔案已儲存至: {log_file}")

# ============================================================
# 更新 ANALYSIS_REPORT.md
# ============================================================
print("\n更新分析報告...")

report_path = Path('/user_data/1141/one_hit/ANALYSIS_REPORT.md')
report_content = report_path.read_text(encoding='utf-8')

# 生成基準模型結果表格
base_results_table = "\n| 網格 | RMSE | MAE | R² |\n|------|------|-----|----|\n"
for grid, result in base_results.items():
    base_results_table += f"| {grid} | {result['rmse']:.4f} | {result['mae']:.4f} | {result['r2']:.4f} |\n"

# 生成參數實驗結論
param_conclusion = f"""
**實驗結論** (執行時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}):
- 最佳序列長度：{seq_df.loc[seq_df['rmse'].idxmin(), 'seq_length']} 小時 (RMSE={seq_df['rmse'].min():.4f})
- 最佳神經元數量：{units_df.loc[units_df['rmse'].idxmin(), 'units']} (RMSE={units_df['rmse'].min():.4f})
- 最佳層數：{layers_df.loc[layers_df['rmse'].idxmin(), 'layers']} 層 (RMSE={layers_df['rmse'].min():.4f})
- 最佳激活函數：{act_df.loc[act_df['rmse'].idxmin(), 'activation']} (RMSE={act_df['rmse'].min():.4f})
"""

# 更新報告中的實驗結論部分
old_conclusion = """**實驗結論** (見程式輸出):
- 最佳序列長度：24 小時（一天週期）
- 最佳神經元數量：64-128
- 最佳層數：2 層
- 最佳激活函數：tanh"""

if old_conclusion in report_content:
    report_content = report_content.replace(old_conclusion, param_conclusion.strip())
elif "**實驗結論**" in report_content:
    # 替換已存在的實驗結論
    report_content = re.sub(
        r'\*\*實驗結論\*\*.*?(?=\n---|\n##|\Z)',
        param_conclusion.strip() + '\n',
        report_content,
        flags=re.DOTALL
    )

# 在時間序列章節添加基準模型結果
if "### 2.4 模型建立" in report_content and "### 2.5 參數效能探討" in report_content:
    # 檢查是否已有基準結果
    if "**基準模型結果**:" not in report_content:
        insert_text = f"\n**基準模型結果**:\n{base_results_table}\n"
        report_content = report_content.replace(
            "### 2.5 參數效能探討",
            insert_text + "### 2.5 參數效能探討"
        )

report_path.write_text(report_content, encoding='utf-8')
print(f"分析報告已更新: {report_path}")
