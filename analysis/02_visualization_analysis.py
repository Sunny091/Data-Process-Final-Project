"""
視覺化觀察階段
對高人流網格資料進行視覺化分析，挑選最適合預測的網格
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
import warnings
import sys
from datetime import datetime
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

output_dir = Path('/user_data/1141/one_hit/log')
output_dir.mkdir(exist_ok=True)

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


log_file = output_dir / \
    f'02_visualization_analysis_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'
sys.stdout = Logger(log_file)

print("=" * 60)
print("載入資料")
print("=" * 60)

# 載入資料
df = pd.read_csv('/user_data/1141/one_hit/data/CityB Challenge Data.csv')
df_valid = df[(df['x'] != 999) & (df['y'] != 999)].copy()

# 載入高人流網格
top_grids = pd.read_csv(output_dir / 'top_traffic_grids.csv')
print(f"選擇前6個高人流網格進行詳細分析")
selected_grids = top_grids.head(6)

# 將時間轉換為小時 (假設 t 是 30 分鐘為單位，0-47 代表 0:00-23:30)
df_valid['hour'] = df_valid['t'] // 2

# 定義週幾 (假設 d=0 是週一)
df_valid['weekday'] = df_valid['d'] % 7

print("\n" + "=" * 60)
print("步驟 1: 各網格的時間序列特性分析")
print("=" * 60)


def extract_hourly_series(df, x, y):
    """提取某網格的每小時人流量時間序列"""
    grid_data = df[(df['x'] == x) & (df['y'] == y)]
    # 按天和小時聚合
    hourly = grid_data.groupby(['d', 'hour']).size().reset_index(name='count')

    # 建立完整的時間索引 (75天 * 24小時)
    full_index = pd.MultiIndex.from_product(
        [range(75), range(24)], names=['d', 'hour'])
    full_df = pd.DataFrame(index=full_index).reset_index()

    # 合併並填補缺失值
    result = full_df.merge(hourly, on=['d', 'hour'], how='left')
    result['count'] = result['count'].fillna(0)

    return result


# 提取各網格的時間序列
grid_series = {}
for idx, row in selected_grids.iterrows():
    x, y = int(row['x']), int(row['y'])
    grid_series[(x, y)] = extract_hourly_series(df_valid, x, y)
    print(f"網格 ({x}, {y}): 提取完成，共 {len(grid_series[(x, y)])} 筆時間序列資料")

print("\n" + "=" * 60)
print("步驟 2: 視覺化分析 - 時間序列圖")
print("=" * 60)

# 繪製各網格的時間序列
fig, axes = plt.subplots(3, 2, figsize=(16, 12))
axes = axes.flatten()

for i, ((x, y), series) in enumerate(grid_series.items()):
    ax = axes[i]
    ax.plot(series['count'].values, linewidth=0.5, alpha=0.8)
    ax.set_title(f'Grid ({x}, {y}) - Hourly Traffic', fontsize=12)
    ax.set_xlabel('Time (hours from day 0)')
    ax.set_ylabel('Traffic Count')

    # 計算統計值
    mean_val = series['count'].mean()
    std_val = series['count'].std()
    ax.axhline(y=mean_val, color='r', linestyle='--',
               alpha=0.7, label=f'Mean: {mean_val:.1f}')
    ax.legend(loc='upper right')

plt.tight_layout()
plt.savefig(output_dir / '02_time_series_comparison.png',
            dpi=150, bbox_inches='tight')
plt.show()
print(f"圖片已儲存至: {output_dir / '02_time_series_comparison.png'}")

print("\n" + "=" * 60)
print("步驟 3: 視覺化分析 - 日週期性分析")
print("=" * 60)

fig, axes = plt.subplots(3, 2, figsize=(16, 12))
axes = axes.flatten()

for i, ((x, y), series) in enumerate(grid_series.items()):
    ax = axes[i]

    # 計算每小時的平均人流量
    hourly_avg = series.groupby('hour')['count'].mean()
    hourly_std = series.groupby('hour')['count'].std()

    ax.bar(range(24), hourly_avg.values, alpha=0.7, color='steelblue')
    ax.errorbar(range(24), hourly_avg.values, yerr=hourly_std.values,
                fmt='none', color='red', capsize=2, alpha=0.5)
    ax.set_title(f'Grid ({x}, {y}) - Hourly Pattern', fontsize=12)
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('Average Traffic Count')
    ax.set_xticks(range(0, 24, 2))

plt.tight_layout()
plt.savefig(output_dir / '02_hourly_pattern.png', dpi=150, bbox_inches='tight')
plt.show()
print(f"圖片已儲存至: {output_dir / '02_hourly_pattern.png'}")

print("\n" + "=" * 60)
print("步驟 4: 視覺化分析 - 週週期性分析")
print("=" * 60)

fig, axes = plt.subplots(3, 2, figsize=(16, 12))
axes = axes.flatten()

weekday_names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']

for i, ((x, y), series) in enumerate(grid_series.items()):
    ax = axes[i]

    # 加入 weekday 資訊
    series['weekday'] = series['d'] % 7
    weekday_avg = series.groupby('weekday')['count'].mean()
    weekday_std = series.groupby('weekday')['count'].std()

    ax.bar(range(7), weekday_avg.values, alpha=0.7, color='coral')
    ax.errorbar(range(7), weekday_avg.values, yerr=weekday_std.values,
                fmt='none', color='darkred', capsize=3, alpha=0.5)
    ax.set_title(f'Grid ({x}, {y}) - Weekly Pattern', fontsize=12)
    ax.set_xlabel('Day of Week')
    ax.set_ylabel('Average Traffic Count')
    ax.set_xticks(range(7))
    ax.set_xticklabels(weekday_names)

plt.tight_layout()
plt.savefig(output_dir / '02_weekly_pattern.png', dpi=150, bbox_inches='tight')
plt.show()
print(f"圖片已儲存至: {output_dir / '02_weekly_pattern.png'}")

print("\n" + "=" * 60)
print("步驟 5: 視覺化分析 - 人流分布直方圖")
print("=" * 60)

fig, axes = plt.subplots(3, 2, figsize=(16, 12))
axes = axes.flatten()

for i, ((x, y), series) in enumerate(grid_series.items()):
    ax = axes[i]

    # 繪製直方圖
    ax.hist(series['count'].values, bins=50, alpha=0.7,
            color='green', edgecolor='black')
    ax.set_title(f'Grid ({x}, {y}) - Traffic Distribution', fontsize=12)
    ax.set_xlabel('Traffic Count')
    ax.set_ylabel('Frequency')

    # 標記統計資訊
    mean_val = series['count'].mean()
    median_val = series['count'].median()
    ax.axvline(x=mean_val, color='red', linestyle='--',
               label=f'Mean: {mean_val:.1f}')
    ax.axvline(x=median_val, color='blue', linestyle='--',
               label=f'Median: {median_val:.1f}')
    ax.legend()

plt.tight_layout()
plt.savefig(output_dir / '02_traffic_distribution.png',
            dpi=150, bbox_inches='tight')
plt.show()
print(f"圖片已儲存至: {output_dir / '02_traffic_distribution.png'}")

print("\n" + "=" * 60)
print("步驟 6: 計算各網格的預測適合度指標")
print("=" * 60)

# 計算各種統計指標來評估預測適合度
analysis_results = []

for (x, y), series in grid_series.items():
    count_values = series['count'].values

    # 1. 基本統計
    mean_val = np.mean(count_values)
    std_val = np.std(count_values)
    cv = std_val / mean_val if mean_val > 0 else 0  # 變異係數

    # 2. 非零資料比例 (資料密度)
    non_zero_ratio = np.sum(count_values > 0) / len(count_values)

    # 3. 自相關性 (lag=1, lag=24 用於判斷日週期性)
    from scipy.signal import correlate
    normalized = (count_values - mean_val) / (std_val + 1e-6)
    autocorr = np.correlate(normalized, normalized, mode='full')
    autocorr = autocorr[len(autocorr)//2:]
    autocorr = autocorr / autocorr[0]  # 正規化
    autocorr_1 = autocorr[1] if len(autocorr) > 1 else 0
    autocorr_24 = autocorr[24] if len(autocorr) > 24 else 0

    # 4. 峰值比例 (判斷是否有明顯高峰)
    threshold = mean_val + 2 * std_val
    peak_ratio = np.sum(count_values > threshold) / len(count_values)

    # 5. 趨勢穩定性 (計算每日平均的變化)
    daily_avg = series.groupby('d')['count'].mean().values
    trend_std = np.std(daily_avg)
    trend_stability = 1 / (1 + trend_std)  # 越穩定值越高

    # 計算綜合評分
    # 好的預測對象應該：有足夠資料、有規律性、不過度雜亂
    predictability_score = (
        0.3 * non_zero_ratio +           # 資料充足
        0.3 * autocorr_24 +              # 日週期性
        0.2 * trend_stability +          # 趨勢穩定
        0.2 * (1 - min(cv, 2) / 2)       # 適度變異性
    )

    result = {
        'x': x,
        'y': y,
        'mean': mean_val,
        'std': std_val,
        'cv': cv,
        'non_zero_ratio': non_zero_ratio,
        'autocorr_1': autocorr_1,
        'autocorr_24': autocorr_24,
        'peak_ratio': peak_ratio,
        'trend_stability': trend_stability,
        'predictability_score': predictability_score
    }
    analysis_results.append(result)

# 轉換為 DataFrame
analysis_df = pd.DataFrame(analysis_results)
analysis_df = analysis_df.sort_values('predictability_score', ascending=False)

print("\n網格預測適合度分析結果:")
print("-" * 80)
print(f"{'網格座標':<15} {'平均值':<10} {'變異係數':<10} {'資料密度':<10} {'日週期性':<10} {'預測分數':<10}")
print("-" * 80)
for _, row in analysis_df.iterrows():
    print(f"({int(row['x'])}, {int(row['y'])}){'':<5} "
          f"{row['mean']:<10.2f} {row['cv']:<10.2f} {row['non_zero_ratio']:<10.2f} "
          f"{row['autocorr_24']:<10.2f} {row['predictability_score']:<10.4f}")

# 儲存分析結果
analysis_df.to_csv(output_dir / 'grid_analysis_results.csv', index=False)

# 選擇前3個最適合預測的網格
best_grids = analysis_df.head(3)
best_grids.to_csv(
    output_dir / 'selected_grids_for_prediction.csv', index=False)

print("\n" + "=" * 60)
print("結論：選擇最適合預測的三個網格")
print("=" * 60)

for i, (_, row) in enumerate(best_grids.iterrows()):
    print(f"\n#{i+1} 網格 ({int(row['x'])}, {int(row['y'])})")
    print(f"  - 預測適合度分數: {row['predictability_score']:.4f}")
    print(f"  - 平均人流量: {row['mean']:.2f}")
    print(f"  - 資料密度: {row['non_zero_ratio']*100:.1f}%")
    print(f"  - 日週期性相關: {row['autocorr_24']:.4f}")

print("\n選擇理由:")
print("1. 資料密度高：非零資料比例高，確保有足夠資料進行訓練")
print("2. 週期性明顯：日週期自相關係數高，表示人流有規律的日變化模式")
print("3. 趨勢穩定：日均人流變化不大，減少非穩態時間序列的建模難度")
print("4. 適度變異：有足夠的變異提供學習信號，但不過度雜亂")

# 儲存選擇說明
explanation = """
# 網格選擇說明

## 評估指標

1. **資料密度 (non_zero_ratio)**
   - 計算非零人流記錄的比例
   - 高密度表示該網格經常有人流，資料充足

2. **日週期性 (autocorr_24)**
   - 計算 lag=24 小時的自相關係數
   - 高值表示人流具有明顯的日規律

3. **趨勢穩定性 (trend_stability)**
   - 計算每日平均人流的標準差倒數
   - 高值表示長期趨勢穩定

4. **變異係數 (cv)**
   - 標準差除以平均值
   - 適中的變異性有助於模型學習

## 綜合評分公式

predictability_score = 0.3 * 資料密度 + 0.3 * 日週期性 + 0.2 * 趨勢穩定性 + 0.2 * (1 - 變異係數正規化)

## 選擇結果

根據綜合評分，選擇了預測適合度最高的三個網格進行後續時間序列預測和分類模型建立。
"""

with open(output_dir / 'grid_selection_explanation.txt', 'w', encoding='utf-8') as f:
    f.write(explanation)

print(f"\n分析結果已儲存至: {output_dir}")
