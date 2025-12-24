"""
資料整理與觀察 - Part 1
找出人流量最多的網格並在地圖中標記位置
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
import sys
from datetime import datetime
warnings.filterwarnings('ignore')

# 設定中文字體
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 建立輸出資料夾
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
    f'01_data_exploration_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'
sys.stdout = Logger(log_file)

print("=" * 60)
print("步驟 1: 載入資料")
print("=" * 60)

# 載入 CityB 資料
data_path = '/user_data/1141/one_hit/data/CityB Challenge Data.csv'
df = pd.read_csv(data_path)

print(f"資料形狀: {df.shape}")
print(f"資料欄位: {df.columns.tolist()}")
print(f"\n資料預覽:")
print(df.head(10))

print(f"\n資料統計:")
print(df.describe())

# 確認資料範圍
print(
    f"\n天數範圍 (d): {df['d'].min()} - {df['d'].max()} (共 {df['d'].nunique()} 天)")
print(
    f"時間範圍 (t): {df['t'].min()} - {df['t'].max()} (共 {df['t'].nunique()} 個時間點)")
print(f"X座標範圍: {df['x'].min()} - {df['x'].max()}")
print(f"Y座標範圍: {df['y'].min()} - {df['y'].max()}")
print(f"總用戶數: {df['uid'].nunique()}")

# 過濾掉特殊值 (999 表示位置不明)
df_valid = df[(df['x'] != 999) & (df['y'] != 999)].copy()
print(f"\n過濾掉位置不明的資料後: {len(df_valid)} 筆 (原 {len(df)} 筆)")

print("\n" + "=" * 60)
print("步驟 2: 計算各網格的累積人流量")
print("=" * 60)

# 計算每個網格的人流量 (計算出現次數)
grid_traffic = df_valid.groupby(
    ['x', 'y']).size().reset_index(name='total_count')
grid_traffic = grid_traffic.sort_values('total_count', ascending=False)

print("人流量最多的前10個網格:")
print(grid_traffic.head(10))

# 選出人流量最多的網格 (至少3個)
top_grids = grid_traffic.head(10).copy()
print(f"\n選擇人流量最多的 10 個網格進行分析")

print("\n" + "=" * 60)
print("步驟 3: 在地圖中標記人流量最多的網格位置")
print("=" * 60)

# 建立熱力圖
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# 左圖: 全區域人流分布熱力圖
ax1 = axes[0]
heatmap_data = df_valid.groupby(['x', 'y']).size().reset_index(name='count')
heatmap_pivot = heatmap_data.pivot_table(
    index='y', columns='x', values='count', fill_value=0)

# 使用 imshow 顯示熱力圖
im1 = ax1.imshow(heatmap_pivot.values, cmap='YlOrRd',
                 aspect='auto', origin='lower')
ax1.set_xlabel('X Coordinate', fontsize=12)
ax1.set_ylabel('Y Coordinate', fontsize=12)
ax1.set_title('CityB Grid Traffic Heatmap (75 Days Total)', fontsize=14)
plt.colorbar(im1, ax=ax1, label='Traffic Count')

# 標記前10個高人流網格
for idx, row in top_grids.iterrows():
    # 找到在 heatmap 中的位置
    try:
        x_idx = list(heatmap_pivot.columns).index(row['x'])
        y_idx = list(heatmap_pivot.index).index(row['y'])
        ax1.scatter(x_idx, y_idx, c='blue', s=100, marker='*',
                    edgecolors='white', linewidths=1)
    except:
        pass

# 右圖: 放大顯示高人流區域
ax2 = axes[1]

# 找到高人流區域的範圍
x_center = int(top_grids['x'].median())
y_center = int(top_grids['y'].median())
x_range = (max(1, x_center - 30), min(200, x_center + 30))
y_range = (max(1, y_center - 30), min(200, y_center + 30))

# 篩選該區域的資料
zoom_data = df_valid[(df_valid['x'] >= x_range[0]) & (df_valid['x'] <= x_range[1]) &
                     (df_valid['y'] >= y_range[0]) & (df_valid['y'] <= y_range[1])]
zoom_heatmap = zoom_data.groupby(['x', 'y']).size().reset_index(name='count')
zoom_pivot = zoom_heatmap.pivot_table(
    index='y', columns='x', values='count', fill_value=0)

im2 = ax2.imshow(zoom_pivot.values, cmap='YlOrRd', aspect='auto', origin='lower',
                 extent=[x_range[0], x_range[1], y_range[0], y_range[1]])
ax2.set_xlabel('X Coordinate', fontsize=12)
ax2.set_ylabel('Y Coordinate', fontsize=12)
ax2.set_title(
    f'Zoomed High Traffic Area (X:{x_range[0]}-{x_range[1]}, Y:{y_range[0]}-{y_range[1]})', fontsize=14)
plt.colorbar(im2, ax=ax2, label='Traffic Count')

# 在放大圖上標記前10個高人流網格
for i, (idx, row) in enumerate(top_grids.iterrows()):
    if x_range[0] <= row['x'] <= x_range[1] and y_range[0] <= row['y'] <= y_range[1]:
        ax2.scatter(row['x'], row['y'], c='blue', s=200, marker='*',
                    edgecolors='white', linewidths=2, zorder=5)
        ax2.annotate(f"#{i+1}", (row['x']+0.5, row['y']+0.5), fontsize=10,
                     fontweight='bold', color='white',
                     bbox=dict(boxstyle='round', facecolor='blue', alpha=0.7))

plt.tight_layout()
plt.savefig(output_dir / '01_grid_traffic_heatmap.png',
            dpi=150, bbox_inches='tight')
plt.show()
print(f"圖片已儲存至: {output_dir / '01_grid_traffic_heatmap.png'}")

# 儲存高人流網格資訊
top_grids.to_csv(output_dir / 'top_traffic_grids.csv', index=False)
print(f"高人流網格資訊已儲存至: {output_dir / 'top_traffic_grids.csv'}")

print("\n" + "=" * 60)
print("人流量前10網格詳細資訊")
print("=" * 60)
for i, (idx, row) in enumerate(top_grids.iterrows()):
    print(
        f"#{i+1}: 網格 ({row['x']}, {row['y']}) - 累積人流量: {row['total_count']:,}")
