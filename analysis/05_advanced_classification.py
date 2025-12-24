"""
進階分類模型實驗
包含多種複雜分類任務設計
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import warnings
import sys
from datetime import datetime
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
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

log_file = output_dir / f'05_advanced_classification_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'
sys.stdout = Logger(log_file)

print("=" * 70)
print("進階分類模型實驗")
print("=" * 70)

# ============================================================
# 載入資料
# ============================================================
print("\n載入資料...")
df = pd.read_csv('/user_data/1141/one_hit/data/CityB Challenge Data.csv')
df_valid = df[(df['x'] != 999) & (df['y'] != 999)].copy()
df_valid['hour'] = df_valid['t'] // 2
df_valid['weekday'] = df_valid['d'] % 7

selected_grids = pd.read_csv(output_dir / 'selected_grids_for_prediction.csv')
print(f"選擇的網格: {[(int(r['x']), int(r['y'])) for _, r in selected_grids.iterrows()]}")

# ============================================================
# 任務一：人流爆量預測 (Anomaly/Surge Detection)
# ============================================================
print("\n" + "=" * 70)
print("任務一：人流爆量預測")
print("=" * 70)

print("""
【題目定義】
目標：根據前 N 小時的人流資料，預測下一個時段是否會發生人流爆量

【範例說明】
假設網格 (80, 96) 過去 6 小時的人流量為 [45, 50, 55, 60, 65, 70]
呈現持續上升趨勢，且數值接近歷史高峰
模型預測：「下一小時可能發生人流爆量」→ 標籤為 Surge

【應用場景】
- 商場提前調度保全人員
- 交通管理單位提前疏導
- 緊急應變中心提前準備

【爆量定義】
人流量超過該網格歷史平均值的 1.5 倍
""")

def create_surge_prediction_data(df, grids_df, lookback=6, threshold_multiplier=1.5):
    """建立人流爆量預測資料集"""
    X_data, y_data = [], []

    for _, row in grids_df.iterrows():
        x, y = int(row['x']), int(row['y'])
        grid_data = df[(df['x'] == x) & (df['y'] == y)]

        # 建立完整時間序列
        hourly = grid_data.groupby(['d', 'hour']).size().unstack(fill_value=0)
        for h in range(24):
            if h not in hourly.columns:
                hourly[h] = 0
        hourly = hourly.reindex(columns=range(24), fill_value=0)

        # 展平為連續時間序列
        series = []
        for day in range(75):
            if day in hourly.index:
                series.extend(hourly.loc[day].values)
            else:
                series.extend([0] * 24)
        series = np.array(series)

        # 計算爆量閾值
        mean_val = np.mean(series[series > 0]) if np.sum(series > 0) > 0 else 1
        threshold = mean_val * threshold_multiplier

        # 建立樣本
        for i in range(lookback, len(series) - 1):
            features = series[i-lookback:i]
            # 加入額外特徵
            hour_of_day = i % 24
            day_of_week = (i // 24) % 7

            # 特徵向量: 歷史人流 + 時間特徵 + 統計特徵
            extra_features = [
                hour_of_day / 24,  # 正規化小時
                day_of_week / 7,   # 正規化星期
                np.mean(features),  # 移動平均
                np.std(features),   # 移動標準差
                np.max(features),   # 移動最大值
                (features[-1] - features[0]) / (lookback + 1e-6)  # 趨勢斜率
            ]

            full_features = np.concatenate([features, extra_features])
            X_data.append(full_features)

            # 標籤：下一時段是否爆量
            next_val = series[i]
            y_data.append(1 if next_val > threshold else 0)

    return np.array(X_data), np.array(y_data)

print("\n建立人流爆量預測資料集...")
X_surge, y_surge = create_surge_prediction_data(df_valid, selected_grids, lookback=6)
print(f"資料集形狀: X={X_surge.shape}, y={y_surge.shape}")
print(f"類別分布: Normal={sum(y_surge==0)}, Surge={sum(y_surge==1)}")
print(f"爆量比例: {sum(y_surge==1)/len(y_surge)*100:.2f}%")

# 處理類別不平衡
from sklearn.utils import resample
X_normal = X_surge[y_surge == 0]
X_surge_pos = X_surge[y_surge == 1]
y_normal = y_surge[y_surge == 0]
y_surge_pos = y_surge[y_surge == 1]

# 下採樣多數類
if len(X_normal) > len(X_surge_pos) * 3:
    X_normal_down, y_normal_down = resample(X_normal, y_normal,
                                             n_samples=len(X_surge_pos)*2,
                                             random_state=42)
    X_balanced = np.vstack([X_normal_down, X_surge_pos])
    y_balanced = np.concatenate([y_normal_down, y_surge_pos])
else:
    X_balanced, y_balanced = X_surge, y_surge

print(f"平衡後類別分布: Normal={sum(y_balanced==0)}, Surge={sum(y_balanced==1)}")

# 訓練模型
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_balanced)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_balanced, test_size=0.2,
                                                      random_state=42, stratify=y_balanced)

print("\n訓練人流爆量預測模型...")
clf_surge = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
clf_surge.fit(X_train, y_train)
y_pred_surge = clf_surge.predict(X_test)

print("\n分類報告:")
print(classification_report(y_test, y_pred_surge, target_names=['Normal', 'Surge']))

# 保存人流爆量預測模型
print("\n保存人流爆量預測模型...")
joblib.dump(clf_surge, models_dir / '05_surge_predictor.pkl')
joblib.dump(scaler, models_dir / '05_surge_scaler.pkl')
print(f"  已保存模型至: {models_dir / '05_surge_predictor.pkl'}")

# ============================================================
# 任務二：地點功能分類 (Location Type Classification)
# ============================================================
print("\n" + "=" * 70)
print("任務二：地點功能分類")
print("=" * 70)

print("""
【題目定義】
目標：根據某地點 24 小時的人流模式，判斷該地點的功能類型

【範例說明】
- 商業區模式：早上人流逐漸增加，中午達到高峰，晚間下降
- 住宅區模式：早晚有通勤高峰，中午人流較少
- 交通樞紐模式：全天持續高人流，有多個高峰
- 休閒區模式：週末人流明顯高於週間，下午/晚間為高峰

【注意】
由於我們沒有真實的地點標籤，這裡使用人流模式的聚類結果作為分類標籤
實際應用中可以用真實的土地使用資料作為標籤
""")

from sklearn.cluster import KMeans

def create_location_features(df, grids_df):
    """提取地點的24小時人流模式特徵"""
    features = []
    grid_coords = []

    for _, row in grids_df.iterrows():
        x, y = int(row['x']), int(row['y'])
        grid_data = df[(df['x'] == x) & (df['y'] == y)]

        # 計算平均24小時模式
        hourly_pattern = grid_data.groupby('hour').size().reindex(range(24), fill_value=0).values
        hourly_pattern = hourly_pattern / (np.sum(hourly_pattern) + 1e-6)  # 正規化

        # 計算週間/週末模式差異
        weekday_data = grid_data[grid_data['weekday'] < 5]
        weekend_data = grid_data[grid_data['weekday'] >= 5]

        weekday_pattern = weekday_data.groupby('hour').size().reindex(range(24), fill_value=0).values
        weekend_pattern = weekend_data.groupby('hour').size().reindex(range(24), fill_value=0).values

        weekday_pattern = weekday_pattern / (np.sum(weekday_pattern) + 1e-6)
        weekend_pattern = weekend_pattern / (np.sum(weekend_pattern) + 1e-6)

        # 組合特徵
        feature_vector = np.concatenate([
            hourly_pattern,      # 24小時模式
            weekday_pattern,     # 週間模式
            weekend_pattern,     # 週末模式
            [np.std(hourly_pattern)],  # 日變化幅度
            [np.max(hourly_pattern) - np.min(hourly_pattern)]  # 峰谷差
        ])

        features.append(feature_vector)
        grid_coords.append((x, y))

    return np.array(features), grid_coords

# 擴展網格範圍以獲得更多樣本
extended_grids = pd.read_csv(output_dir / 'top_traffic_grids.csv').head(10)
print(f"\n使用 {len(extended_grids)} 個網格進行地點分類...")

X_location, grid_coords = create_location_features(df_valid, extended_grids)
print(f"特徵形狀: {X_location.shape}")

# 使用 KMeans 產生偽標籤
n_clusters = 3
kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
location_labels = kmeans.fit_predict(X_location)

# 根據聚類中心的特性命名類別
cluster_names = []
for i in range(n_clusters):
    center = kmeans.cluster_centers_[i][:24]
    peak_hour = np.argmax(center)
    if 7 <= peak_hour <= 10:
        cluster_names.append('Commercial/Office')
    elif 17 <= peak_hour <= 21:
        cluster_names.append('Residential')
    else:
        cluster_names.append('Transit Hub')

print(f"聚類結果: {dict(zip(range(n_clusters), cluster_names))}")
for i, name in enumerate(cluster_names):
    print(f"  {name}: {sum(location_labels == i)} 個網格")

# 視覺化聚類中心
fig, axes = plt.subplots(1, n_clusters, figsize=(15, 4))
for i in range(n_clusters):
    ax = axes[i]
    center = kmeans.cluster_centers_[i][:24]
    ax.bar(range(24), center, alpha=0.7, color=['steelblue', 'coral', 'green'][i])
    ax.set_title(f'Cluster {i}: {cluster_names[i]}')
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('Normalized Traffic')
    ax.set_xticks(range(0, 24, 4))

plt.tight_layout()
plt.savefig(output_dir / '05_location_clusters.png', dpi=150, bbox_inches='tight')
plt.show()

# 保存地點聚類模型
print("\n保存地點聚類模型...")
joblib.dump(kmeans, models_dir / '05_location_kmeans.pkl')
print(f"  已保存模型至: {models_dir / '05_location_kmeans.pkl'}")

# ============================================================
# 任務三：多標籤分類 (Multi-label Classification)
# ============================================================
print("\n" + "=" * 70)
print("任務三：多標籤分類")
print("=" * 70)

print("""
【題目定義】
目標：同時預測多個屬性
- 標籤1: 時段 (Morning/Afternoon/Evening)
- 標籤2: 週間/週末 (Weekday/Weekend)
- 標籤3: 人流強度 (Low/Medium/High)

【範例說明】
輸入: 某時段 8 小時的人流序列 [20, 35, 50, 65, 80, 95, 100, 90]
輸出:
  - 時段: Morning (人流上升模式)
  - 日期類型: Weekday (通勤模式明顯)
  - 人流強度: High (數值高於平均)

【應用場景】
一次性判斷多個決策因素，用於綜合決策支援系統
""")

def create_multilabel_data(df, grids_df):
    """建立多標籤分類資料集"""
    X_data = []
    y_period, y_daytype, y_intensity = [], [], []

    for _, row in grids_df.iterrows():
        x, y = int(row['x']), int(row['y'])
        grid_data = df[(df['x'] == x) & (df['y'] == y)]

        hourly = grid_data.groupby(['d', 'hour']).size().unstack(fill_value=0)
        for h in range(24):
            if h not in hourly.columns:
                hourly[h] = 0
        hourly = hourly.reindex(columns=range(24), fill_value=0)

        # 計算人流強度閾值
        all_values = hourly.values.flatten()
        low_thresh = np.percentile(all_values, 33)
        high_thresh = np.percentile(all_values, 67)

        for day in range(75):
            if day not in hourly.index:
                continue
            day_data = hourly.loc[day].values

            # 三個時段
            for period_idx, (start, end) in enumerate([(0, 8), (8, 16), (16, 24)]):
                segment = day_data[start:end]
                X_data.append(segment)

                # 標籤1: 時段
                y_period.append(period_idx)

                # 標籤2: 週間/週末
                y_daytype.append(1 if day % 7 >= 5 else 0)

                # 標籤3: 人流強度
                mean_traffic = np.mean(segment)
                if mean_traffic < low_thresh:
                    y_intensity.append(0)  # Low
                elif mean_traffic < high_thresh:
                    y_intensity.append(1)  # Medium
                else:
                    y_intensity.append(2)  # High

    return np.array(X_data), np.array(y_period), np.array(y_daytype), np.array(y_intensity)

print("\n建立多標籤分類資料集...")
X_multi, y_period, y_daytype, y_intensity = create_multilabel_data(df_valid, selected_grids)
print(f"資料集形狀: X={X_multi.shape}")
print(f"時段分布: Morning={sum(y_period==0)}, Afternoon={sum(y_period==1)}, Evening={sum(y_period==2)}")
print(f"日期分布: Weekday={sum(y_daytype==0)}, Weekend={sum(y_daytype==1)}")
print(f"強度分布: Low={sum(y_intensity==0)}, Medium={sum(y_intensity==1)}, High={sum(y_intensity==2)}")

# 訓練多標籤分類器
scaler_multi = StandardScaler()
X_multi_scaled = scaler_multi.fit_transform(X_multi)

X_tr, X_te, y_period_tr, y_period_te, y_day_tr, y_day_te, y_int_tr, y_int_te = train_test_split(
    X_multi_scaled, y_period, y_daytype, y_intensity, test_size=0.2, random_state=42
)

print("\n訓練多標籤分類模型...")
results_multi = {}

# 時段分類器
clf_period = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
clf_period.fit(X_tr, y_period_tr)
y_pred_period = clf_period.predict(X_te)
results_multi['Period'] = accuracy_score(y_period_te, y_pred_period)

# 日期類型分類器
clf_daytype = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
clf_daytype.fit(X_tr, y_day_tr)
y_pred_daytype = clf_daytype.predict(X_te)
results_multi['DayType'] = accuracy_score(y_day_te, y_pred_daytype)

# 人流強度分類器
clf_intensity = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
clf_intensity.fit(X_tr, y_int_tr)
y_pred_intensity = clf_intensity.predict(X_te)
results_multi['Intensity'] = accuracy_score(y_int_te, y_pred_intensity)

print("\n多標籤分類結果:")
for label, acc in results_multi.items():
    print(f"  {label}: Accuracy = {acc:.4f}")

# 保存多標籤分類模型
print("\n保存多標籤分類模型...")
joblib.dump(clf_period, models_dir / '05_multilabel_period.pkl')
joblib.dump(clf_daytype, models_dir / '05_multilabel_daytype.pkl')
joblib.dump(clf_intensity, models_dir / '05_multilabel_intensity.pkl')
joblib.dump(scaler_multi, models_dir / '05_multilabel_scaler.pkl')
print(f"  已保存多標籤分類模型至: {models_dir}")

# 計算聯合準確率 (三個標籤都正確)
joint_correct = sum((y_pred_period == y_period_te) &
                    (y_pred_daytype == y_day_te) &
                    (y_pred_intensity == y_int_te))
joint_accuracy = joint_correct / len(y_period_te)
print(f"  Joint Accuracy (all 3 correct): {joint_accuracy:.4f}")

# ============================================================
# 任務四：時空序列分類 (Spatio-Temporal Classification)
# ============================================================
print("\n" + "=" * 70)
print("任務四：時空序列分類")
print("=" * 70)

print("""
【題目定義】
目標：結合時間序列和空間信息進行分類

輸入格式：5x5 網格區域 × 4 個連續時間點 = 5×5×4 的三維張量
輸出：預測該區域在下一時間點的整體狀態
  - 狀態0: 平穩 (區域整體人流變化不大)
  - 狀態1: 上升 (區域整體人流呈上升趨勢)
  - 狀態2: 下降 (區域整體人流呈下降趨勢)
  - 狀態3: 集中 (人流向中心聚集)
  - 狀態4: 分散 (人流向外圍擴散)

【範例說明】
假設我們觀察以網格 (80, 95) 為中心的 5x5 區域
在過去 4 小時，人流逐漸從外圍移動到中心
模型預測：「集中」狀態，可能有活動或事件吸引人群

【應用場景】
- 大型活動人群監控
- 緊急疏散決策支援
- 城市規劃分析
""")

def create_spatiotemporal_data(df, center_grids, time_steps=4, grid_size=5):
    """建立時空序列分類資料集"""
    # 預先建立查找表
    filtered = df.copy()
    grouped = filtered.groupby(['d', 'hour', 'x', 'y']).size().reset_index(name='count')
    lookup = {(r['d'], r['hour'], r['x'], r['y']): r['count']
              for _, r in grouped.iterrows()}

    X_data, y_data = [], []
    half_size = grid_size // 2

    for _, row in center_grids.iterrows():
        cx, cy = int(row['x']), int(row['y'])

        for day in range(75):
            for start_hour in range(0, 24 - time_steps - 1):
                # 建立 5x5 x time_steps 的時空張量
                tensor = np.zeros((grid_size, grid_size, time_steps))

                for t in range(time_steps):
                    hour = start_hour + t
                    for dx in range(-half_size, half_size + 1):
                        for dy in range(-half_size, half_size + 1):
                            x, y = cx + dx, cy + dy
                            count = lookup.get((day, hour, x, y), 0)
                            tensor[dy + half_size, dx + half_size, t] = count

                # 計算下一時間點的狀態
                next_hour = start_hour + time_steps
                next_tensor = np.zeros((grid_size, grid_size))
                for dx in range(-half_size, half_size + 1):
                    for dy in range(-half_size, half_size + 1):
                        x, y = cx + dx, cy + dy
                        count = lookup.get((day, next_hour, x, y), 0)
                        next_tensor[dy + half_size, dx + half_size] = count

                # 計算趨勢特徵
                prev_total = np.sum(tensor[:, :, -1])
                next_total = np.sum(next_tensor)
                change_ratio = (next_total - prev_total) / (prev_total + 1e-6)

                # 計算空間集中度
                prev_center = np.sum(tensor[1:4, 1:4, -1])
                next_center = np.sum(next_tensor[1:4, 1:4])
                prev_edge = prev_total - prev_center
                next_edge = next_total - next_center

                center_ratio_change = (next_center / (next_total + 1e-6)) - \
                                      (prev_center / (prev_total + 1e-6))

                # 分類標籤
                if abs(change_ratio) < 0.1:
                    label = 0  # 平穩
                elif change_ratio >= 0.1:
                    label = 1  # 上升
                elif change_ratio <= -0.1:
                    label = 2  # 下降

                if center_ratio_change > 0.05:
                    label = 3  # 集中
                elif center_ratio_change < -0.05:
                    label = 4  # 分散

                # 展平張量作為特徵
                X_data.append(tensor.flatten())
                y_data.append(label)

    return np.array(X_data), np.array(y_data)

print("\n建立時空序列分類資料集...")
X_st, y_st = create_spatiotemporal_data(df_valid, selected_grids.head(2),
                                         time_steps=4, grid_size=5)
print(f"資料集形狀: X={X_st.shape}, y={y_st.shape}")

label_names = ['Stable', 'Rising', 'Falling', 'Concentrating', 'Dispersing']
for i, name in enumerate(label_names):
    print(f"  {name}: {sum(y_st==i)}")

# 訓練時空分類器
scaler_st = StandardScaler()
X_st_scaled = scaler_st.fit_transform(X_st)

X_tr_st, X_te_st, y_tr_st, y_te_st = train_test_split(
    X_st_scaled, y_st, test_size=0.2, random_state=42, stratify=y_st
)

print("\n訓練時空序列分類模型...")
clf_st = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
clf_st.fit(X_tr_st, y_tr_st)
y_pred_st = clf_st.predict(X_te_st)

print("\n分類報告:")
print(classification_report(y_te_st, y_pred_st, target_names=label_names))

# 保存時空序列分類模型
print("\n保存時空序列分類模型...")
joblib.dump(clf_st, models_dir / '05_spatiotemporal_classifier.pkl')
joblib.dump(scaler_st, models_dir / '05_spatiotemporal_scaler.pkl')
print(f"  已保存模型至: {models_dir / '05_spatiotemporal_classifier.pkl'}")

# ============================================================
# 參數效能探討
# ============================================================
print("\n" + "=" * 70)
print("參數效能探討")
print("=" * 70)

# ------------------------------------------------------------
# 探討一：人流爆量預測 - 不同參數組合的效能比較
# ------------------------------------------------------------
print("\n【探討一】人流爆量預測 - 參數效能比較")
print("-" * 50)

# 1.1 不同 lookback 時間窗口的比較
print("\n1.1 不同 lookback 時間窗口的效能比較:")
lookback_values = [3, 6, 12, 24]
lookback_results = []

for lb in lookback_values:
    X_lb, y_lb = create_surge_prediction_data(df_valid, selected_grids, lookback=lb)

    # 處理類別不平衡
    X_normal_lb = X_lb[y_lb == 0]
    X_surge_lb = X_lb[y_lb == 1]
    y_normal_lb = y_lb[y_lb == 0]
    y_surge_lb = y_lb[y_lb == 1]

    if len(X_normal_lb) > len(X_surge_lb) * 3 and len(X_surge_lb) > 0:
        X_normal_down, y_normal_down = resample(X_normal_lb, y_normal_lb,
                                                 n_samples=len(X_surge_lb)*2,
                                                 random_state=42)
        X_bal = np.vstack([X_normal_down, X_surge_lb])
        y_bal = np.concatenate([y_normal_down, y_surge_lb])
    else:
        X_bal, y_bal = X_lb, y_lb

    if len(np.unique(y_bal)) < 2:
        continue

    scaler_lb = StandardScaler()
    X_scaled_lb = scaler_lb.fit_transform(X_bal)
    X_tr_lb, X_te_lb, y_tr_lb, y_te_lb = train_test_split(
        X_scaled_lb, y_bal, test_size=0.2, random_state=42, stratify=y_bal)

    clf_lb = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf_lb.fit(X_tr_lb, y_tr_lb)
    y_pred_lb = clf_lb.predict(X_te_lb)

    acc = accuracy_score(y_te_lb, y_pred_lb)
    f1 = f1_score(y_te_lb, y_pred_lb)
    lookback_results.append({'lookback': lb, 'accuracy': acc, 'f1_score': f1})
    print(f"  lookback={lb:2d}: Accuracy={acc:.4f}, F1={f1:.4f}")

# 1.2 不同 threshold_multiplier 的比較
print("\n1.2 不同 threshold_multiplier 的效能比較:")
threshold_values = [1.2, 1.5, 2.0, 2.5]
threshold_results = []

for thresh in threshold_values:
    X_th, y_th = create_surge_prediction_data(df_valid, selected_grids,
                                               lookback=6, threshold_multiplier=thresh)

    # 處理類別不平衡
    X_normal_th = X_th[y_th == 0]
    X_surge_th = X_th[y_th == 1]
    y_normal_th = y_th[y_th == 0]
    y_surge_th = y_th[y_th == 1]

    if len(X_surge_th) < 10:
        print(f"  threshold={thresh}: 爆量樣本不足，跳過")
        continue

    if len(X_normal_th) > len(X_surge_th) * 3:
        X_normal_down, y_normal_down = resample(X_normal_th, y_normal_th,
                                                 n_samples=len(X_surge_th)*2,
                                                 random_state=42)
        X_bal_th = np.vstack([X_normal_down, X_surge_th])
        y_bal_th = np.concatenate([y_normal_down, y_surge_th])
    else:
        X_bal_th, y_bal_th = X_th, y_th

    scaler_th = StandardScaler()
    X_scaled_th = scaler_th.fit_transform(X_bal_th)
    X_tr_th, X_te_th, y_tr_th, y_te_th = train_test_split(
        X_scaled_th, y_bal_th, test_size=0.2, random_state=42, stratify=y_bal_th)

    clf_th = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf_th.fit(X_tr_th, y_tr_th)
    y_pred_th = clf_th.predict(X_te_th)

    acc = accuracy_score(y_te_th, y_pred_th)
    f1 = f1_score(y_te_th, y_pred_th)
    surge_ratio = sum(y_th==1)/len(y_th)*100
    threshold_results.append({'threshold': thresh, 'accuracy': acc, 'f1_score': f1, 'surge_ratio': surge_ratio})
    print(f"  threshold={thresh}: Accuracy={acc:.4f}, F1={f1:.4f}, Surge比例={surge_ratio:.1f}%")

# 1.3 不同 n_estimators 的比較
print("\n1.3 不同 n_estimators 的效能比較:")
n_estimators_values = [50, 100, 200, 300]
n_est_results = []

for n_est in n_estimators_values:
    clf_nest = RandomForestClassifier(n_estimators=n_est, random_state=42, n_jobs=-1)
    clf_nest.fit(X_train, y_train)
    y_pred_nest = clf_nest.predict(X_test)

    acc = accuracy_score(y_test, y_pred_nest)
    f1 = f1_score(y_test, y_pred_nest)
    n_est_results.append({'n_estimators': n_est, 'accuracy': acc, 'f1_score': f1})
    print(f"  n_estimators={n_est:3d}: Accuracy={acc:.4f}, F1={f1:.4f}")

# ------------------------------------------------------------
# 探討二：地點功能分類 - 不同聚類數量的比較
# ------------------------------------------------------------
print("\n【探討二】地點功能分類 - 聚類數量探討")
print("-" * 50)

from sklearn.metrics import silhouette_score, calinski_harabasz_score

cluster_range = range(2, 7)
cluster_results = []

print("\n不同聚類數量的效能比較:")
for n_clust in cluster_range:
    kmeans_test = KMeans(n_clusters=n_clust, random_state=42, n_init=10)
    labels_test = kmeans_test.fit_predict(X_location)

    # 計算聚類品質指標
    silhouette = silhouette_score(X_location, labels_test)
    calinski = calinski_harabasz_score(X_location, labels_test)
    inertia = kmeans_test.inertia_

    cluster_results.append({
        'n_clusters': n_clust,
        'silhouette': silhouette,
        'calinski_harabasz': calinski,
        'inertia': inertia
    })
    print(f"  n_clusters={n_clust}: Silhouette={silhouette:.4f}, Calinski-Harabasz={calinski:.1f}, Inertia={inertia:.1f}")

# ------------------------------------------------------------
# 探討三：多標籤分類 - 不同模型的比較
# ------------------------------------------------------------
print("\n【探討三】多標籤分類 - 模型比較")
print("-" * 50)

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

models_to_compare = {
    'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'GradientBoosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
    'MLP': MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, random_state=42)
}

model_comparison_results = {label: {} for label in ['Period', 'DayType', 'Intensity']}

print("\n不同模型在各標籤上的準確率:")
for model_name, model in models_to_compare.items():
    # 時段分類
    model_period = model.__class__(**model.get_params())
    model_period.fit(X_tr, y_period_tr)
    acc_period = accuracy_score(y_period_te, model_period.predict(X_te))
    model_comparison_results['Period'][model_name] = acc_period

    # 日期類型分類
    model_daytype = model.__class__(**model.get_params())
    model_daytype.fit(X_tr, y_day_tr)
    acc_daytype = accuracy_score(y_day_te, model_daytype.predict(X_te))
    model_comparison_results['DayType'][model_name] = acc_daytype

    # 人流強度分類
    model_intensity = model.__class__(**model.get_params())
    model_intensity.fit(X_tr, y_int_tr)
    acc_intensity = accuracy_score(y_int_te, model_intensity.predict(X_te))
    model_comparison_results['Intensity'][model_name] = acc_intensity

    avg_acc = (acc_period + acc_daytype + acc_intensity) / 3
    print(f"  {model_name:20s}: Period={acc_period:.4f}, DayType={acc_daytype:.4f}, Intensity={acc_intensity:.4f}, Avg={avg_acc:.4f}")

# ------------------------------------------------------------
# 探討四：時空序列分類 - 不同參數組合的比較
# ------------------------------------------------------------
print("\n【探討四】時空序列分類 - 參數探討")
print("-" * 50)

# 4.1 不同 time_steps 的比較
print("\n4.1 不同 time_steps 的效能比較:")
time_steps_values = [2, 4, 6, 8]
time_steps_results = []

for ts in time_steps_values:
    X_ts, y_ts = create_spatiotemporal_data(df_valid, selected_grids.head(2),
                                             time_steps=ts, grid_size=5)

    if len(np.unique(y_ts)) < 2:
        continue

    scaler_ts = StandardScaler()
    X_ts_scaled = scaler_ts.fit_transform(X_ts)

    X_tr_ts, X_te_ts, y_tr_ts, y_te_ts = train_test_split(
        X_ts_scaled, y_ts, test_size=0.2, random_state=42, stratify=y_ts)

    clf_ts = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf_ts.fit(X_tr_ts, y_tr_ts)
    y_pred_ts = clf_ts.predict(X_te_ts)

    acc = accuracy_score(y_te_ts, y_pred_ts)
    time_steps_results.append({'time_steps': ts, 'accuracy': acc, 'feature_dim': X_ts.shape[1]})
    print(f"  time_steps={ts}: Accuracy={acc:.4f}, 特徵維度={X_ts.shape[1]}")

# 4.2 不同 grid_size 的比較
print("\n4.2 不同 grid_size 的效能比較:")
grid_size_values = [3, 5, 7]
grid_size_results = []

for gs in grid_size_values:
    X_gs, y_gs = create_spatiotemporal_data(df_valid, selected_grids.head(2),
                                             time_steps=4, grid_size=gs)

    if len(np.unique(y_gs)) < 2:
        continue

    scaler_gs = StandardScaler()
    X_gs_scaled = scaler_gs.fit_transform(X_gs)

    X_tr_gs, X_te_gs, y_tr_gs, y_te_gs = train_test_split(
        X_gs_scaled, y_gs, test_size=0.2, random_state=42, stratify=y_gs)

    clf_gs = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf_gs.fit(X_tr_gs, y_tr_gs)
    y_pred_gs = clf_gs.predict(X_te_gs)

    acc = accuracy_score(y_te_gs, y_pred_gs)
    grid_size_results.append({'grid_size': gs, 'accuracy': acc, 'feature_dim': X_gs.shape[1]})
    print(f"  grid_size={gs}x{gs}: Accuracy={acc:.4f}, 特徵維度={X_gs.shape[1]}")

# ============================================================
# 參數探討視覺化
# ============================================================
print("\n繪製參數探討結果...")

fig_param, axes_param = plt.subplots(2, 3, figsize=(18, 12))

# 1. Lookback 效能比較
ax1 = axes_param[0, 0]
if lookback_results:
    lb_df = pd.DataFrame(lookback_results)
    x_pos = range(len(lb_df))
    width = 0.35
    ax1.bar([p - width/2 for p in x_pos], lb_df['accuracy'], width, label='Accuracy', color='steelblue', alpha=0.7)
    ax1.bar([p + width/2 for p in x_pos], lb_df['f1_score'], width, label='F1 Score', color='coral', alpha=0.7)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(lb_df['lookback'])
    ax1.set_xlabel('Lookback (hours)')
    ax1.set_ylabel('Score')
    ax1.set_title('Task 1: Lookback Window Effect')
    ax1.legend()
    ax1.set_ylim([0, 1])

# 2. Threshold 效能比較
ax2 = axes_param[0, 1]
if threshold_results:
    th_df = pd.DataFrame(threshold_results)
    x_pos = range(len(th_df))
    ax2.bar([p - width/2 for p in x_pos], th_df['accuracy'], width, label='Accuracy', color='steelblue', alpha=0.7)
    ax2.bar([p + width/2 for p in x_pos], th_df['f1_score'], width, label='F1 Score', color='coral', alpha=0.7)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(th_df['threshold'])
    ax2.set_xlabel('Threshold Multiplier')
    ax2.set_ylabel('Score')
    ax2.set_title('Task 1: Threshold Effect')
    ax2.legend()
    ax2.set_ylim([0, 1])

# 3. n_estimators 效能比較
ax3 = axes_param[0, 2]
if n_est_results:
    nest_df = pd.DataFrame(n_est_results)
    ax3.plot(nest_df['n_estimators'], nest_df['accuracy'], 'o-', label='Accuracy', color='steelblue', linewidth=2, markersize=8)
    ax3.plot(nest_df['n_estimators'], nest_df['f1_score'], 's-', label='F1 Score', color='coral', linewidth=2, markersize=8)
    ax3.set_xlabel('n_estimators')
    ax3.set_ylabel('Score')
    ax3.set_title('Task 1: n_estimators Effect')
    ax3.legend()
    ax3.set_ylim([0, 1])

# 4. 聚類數量比較 (Elbow + Silhouette)
ax4 = axes_param[1, 0]
if cluster_results:
    clust_df = pd.DataFrame(cluster_results)
    ax4_twin = ax4.twinx()
    line1, = ax4.plot(clust_df['n_clusters'], clust_df['inertia'], 'o-', color='steelblue', linewidth=2, markersize=8, label='Inertia')
    line2, = ax4_twin.plot(clust_df['n_clusters'], clust_df['silhouette'], 's-', color='coral', linewidth=2, markersize=8, label='Silhouette')
    ax4.set_xlabel('Number of Clusters')
    ax4.set_ylabel('Inertia', color='steelblue')
    ax4_twin.set_ylabel('Silhouette Score', color='coral')
    ax4.set_title('Task 2: Cluster Number Selection')
    ax4.legend(handles=[line1, line2], loc='center right')

# 5. 多標籤分類模型比較
ax5 = axes_param[1, 1]
model_names = list(models_to_compare.keys())
x_pos = np.arange(len(model_names))
width = 0.25
ax5.bar(x_pos - width, [model_comparison_results['Period'][m] for m in model_names], width, label='Period', alpha=0.7)
ax5.bar(x_pos, [model_comparison_results['DayType'][m] for m in model_names], width, label='DayType', alpha=0.7)
ax5.bar(x_pos + width, [model_comparison_results['Intensity'][m] for m in model_names], width, label='Intensity', alpha=0.7)
ax5.set_xticks(x_pos)
ax5.set_xticklabels(['RF', 'GB', 'LR', 'MLP'], rotation=0)
ax5.set_xlabel('Model')
ax5.set_ylabel('Accuracy')
ax5.set_title('Task 3: Model Comparison')
ax5.legend()
ax5.set_ylim([0, 1])

# 6. 時空序列參數比較
ax6 = axes_param[1, 2]
if time_steps_results and grid_size_results:
    ts_df = pd.DataFrame(time_steps_results)
    gs_df = pd.DataFrame(grid_size_results)

    x_pos_ts = range(len(ts_df))
    x_pos_gs = range(len(ts_df), len(ts_df) + len(gs_df))

    ax6.bar(x_pos_ts, ts_df['accuracy'], color='steelblue', alpha=0.7, label='time_steps')
    ax6.bar(x_pos_gs, gs_df['accuracy'], color='coral', alpha=0.7, label='grid_size')

    labels = [f'ts={t}' for t in ts_df['time_steps']] + [f'gs={g}' for g in gs_df['grid_size']]
    ax6.set_xticks(list(x_pos_ts) + list(x_pos_gs))
    ax6.set_xticklabels(labels, rotation=45)
    ax6.set_ylabel('Accuracy')
    ax6.set_title('Task 4: Time Steps & Grid Size Effect')
    ax6.legend()
    ax6.set_ylim([0, 1])

plt.tight_layout()
plt.savefig(output_dir / '05_parameter_analysis.png', dpi=150, bbox_inches='tight')
plt.show()

# 儲存參數探討結果
import json
param_analysis_results = {
    'lookback_analysis': lookback_results,
    'threshold_analysis': threshold_results,
    'n_estimators_analysis': n_est_results,
    'cluster_analysis': cluster_results,
    'model_comparison': model_comparison_results,
    'time_steps_analysis': time_steps_results,
    'grid_size_analysis': grid_size_results
}

with open(output_dir / '05_parameter_analysis_results.json', 'w') as f:
    json.dump(param_analysis_results, f, indent=2)

print("\n參數探討結果已儲存至:")
print(f"  - {output_dir / '05_parameter_analysis.png'}")
print(f"  - {output_dir / '05_parameter_analysis_results.json'}")

# ============================================================
# 視覺化所有進階分類結果
# ============================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 12))

# 人流爆量預測
ax1 = axes[0, 0]
cm1 = confusion_matrix(y_test, y_pred_surge)
sns.heatmap(cm1, annot=True, fmt='d', cmap='Blues', ax=ax1,
            xticklabels=['Normal', 'Surge'], yticklabels=['Normal', 'Surge'])
ax1.set_title('Task 1: Surge Prediction')
ax1.set_xlabel('Predicted')
ax1.set_ylabel('Actual')

# 多標籤分類結果
ax2 = axes[0, 1]
labels = list(results_multi.keys()) + ['Joint']
values = list(results_multi.values()) + [joint_accuracy]
colors = ['steelblue', 'coral', 'green', 'purple']
ax2.bar(labels, values, color=colors, alpha=0.7)
ax2.set_ylabel('Accuracy')
ax2.set_title('Task 3: Multi-label Classification')
ax2.set_ylim([0, 1])
for i, v in enumerate(values):
    ax2.text(i, v + 0.02, f'{v:.2f}', ha='center')

# 時空分類混淆矩陣
ax3 = axes[1, 0]
cm3 = confusion_matrix(y_te_st, y_pred_st)
sns.heatmap(cm3, annot=True, fmt='d', cmap='Blues', ax=ax3,
            xticklabels=label_names, yticklabels=label_names)
ax3.set_title('Task 4: Spatio-Temporal Classification')
ax3.set_xlabel('Predicted')
ax3.set_ylabel('Actual')
ax3.tick_params(axis='x', rotation=45)

# 所有任務準確率比較
ax4 = axes[1, 1]
task_names = ['Surge\nPrediction', 'Location\nClustering', 'Multi-label\n(Joint)', 'Spatio-\nTemporal']
task_scores = [
    accuracy_score(y_test, y_pred_surge),
    1.0,  # 聚類無準確率概念
    joint_accuracy,
    accuracy_score(y_te_st, y_pred_st)
]
colors = ['steelblue', 'gray', 'coral', 'green']
ax4.bar(task_names, task_scores, color=colors, alpha=0.7)
ax4.set_ylabel('Accuracy / Score')
ax4.set_title('All Advanced Classification Tasks')
ax4.set_ylim([0, 1])
for i, v in enumerate(task_scores):
    ax4.text(i, v + 0.02, f'{v:.2f}', ha='center')

plt.tight_layout()
plt.savefig(output_dir / '05_advanced_classification.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# 儲存結果
# ============================================================
import json
results = {
    'Task1_SurgePrediction': {
        'accuracy': float(accuracy_score(y_test, y_pred_surge)),
        'f1_score': float(f1_score(y_test, y_pred_surge)),
        'description': '根據歷史人流預測下一時段是否發生爆量'
    },
    'Task2_LocationClustering': {
        'n_clusters': n_clusters,
        'cluster_names': cluster_names,
        'description': '根據24小時人流模式對地點進行功能分類'
    },
    'Task3_MultiLabel': {
        'period_accuracy': float(results_multi['Period']),
        'daytype_accuracy': float(results_multi['DayType']),
        'intensity_accuracy': float(results_multi['Intensity']),
        'joint_accuracy': float(joint_accuracy),
        'description': '同時預測時段、日期類型和人流強度'
    },
    'Task4_SpatioTemporal': {
        'accuracy': float(accuracy_score(y_te_st, y_pred_st)),
        'n_classes': 5,
        'class_names': label_names,
        'description': '結合時間序列和空間信息預測區域狀態變化'
    }
}

with open(output_dir / '05_advanced_classification_results.json', 'w') as f:
    json.dump(results, f, indent=2)

print("\n" + "=" * 70)
print("進階分類模型實驗完成")
print("=" * 70)
print("\n【總結】")
print("任務1 (人流爆量預測):")
print(f"  - 準確率: {accuracy_score(y_test, y_pred_surge):.4f}")
print(f"  - F1 Score: {f1_score(y_test, y_pred_surge):.4f}")
print("\n任務2 (地點功能分類):")
print(f"  - 成功將網格分為 {n_clusters} 種功能類型")
print("\n任務3 (多標籤分類):")
print(f"  - 時段準確率: {results_multi['Period']:.4f}")
print(f"  - 日期類型準確率: {results_multi['DayType']:.4f}")
print(f"  - 人流強度準確率: {results_multi['Intensity']:.4f}")
print(f"  - 聯合準確率: {joint_accuracy:.4f}")
print("\n任務4 (時空序列分類):")
print(f"  - 5類狀態分類準確率: {accuracy_score(y_te_st, y_pred_st):.4f}")
