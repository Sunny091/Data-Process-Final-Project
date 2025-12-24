# CityB 人流量時間序列分析與預測

數據處理期末專案 - 使用 CityB 城市人流資料進行時間序列預測與分類模型建立。

## 專案簡介

本專案分析 CityB 的人流資料（約 2400 萬筆記錄，75 天），建立以下模型：

- **時間序列預測**：使用 LSTM 預測特定網格的人流量
- **時段分類 (DNN)**：根據人流模式判斷早上/下午/晚上
- **週間/週末分類 (CNN)**：根據空間人流分布判斷日期類型
- **進階分類**：人流爆量預測、地點功能分類、多標籤分類、時空序列分類

## 專案結構

```
.
├── analysis/                    # 分析程式
│   ├── 01_data_exploration.py       # 資料探索與網格選擇
│   ├── 02_visualization_analysis.py # 視覺化分析
│   ├── 03_time_series_prediction.py # LSTM 時間序列預測
│   ├── 04_classification_model.py   # DNN/CNN 分類模型
│   ├── 04_classification_sklearn.py # sklearn 版分類模型
│   ├── 05_advanced_classification.py # 進階分類任務
│   ├── complete_analysis.ipynb      # Jupyter Notebook 完整版
│   └── run_all_analysis.py          # 主執行程式
├── data/                        # 資料目錄
│   └── CityB Challenge Data.csv.gz  # 壓縮資料檔
├── log/                         # 輸出結果 (圖表、日誌)
├── models/                      # 訓練好的模型
├── ANALYSIS_REPORT.md           # 完整分析報告
├── requirements.txt             # 套件需求
└── run_analysis.sh              # 執行腳本
```

## 環境安裝

```bash
# 建立虛擬環境
python -m venv .venv
source .venv/bin/activate

# 安裝套件
pip install -r requirements.txt
```

### 套件需求

- pandas >= 1.3.0
- numpy >= 1.20.0
- matplotlib >= 3.4.0
- seaborn >= 0.11.0
- scikit-learn >= 0.24.0
- tensorflow >= 2.6.0
- scipy >= 1.7.0

## 執行方式

```bash
# 解壓縮資料
gunzip -k data/CityB\ Challenge\ Data.csv.gz

# 執行完整分析
python analysis/run_all_analysis.py

# 或分別執行各步驟
python analysis/01_data_exploration.py
python analysis/02_visualization_analysis.py
python analysis/03_time_series_prediction.py
python analysis/04_classification_model.py
python analysis/05_advanced_classification.py
```

## 模型效能

### 時間序列預測 (LSTM)

| 網格 | RMSE | MAE | R² |
|------|------|-----|----|
| (80, 96) | 13.19 | 9.80 | 0.876 |
| (80, 95) | 16.24 | 11.61 | 0.859 |
| (79, 93) | 16.03 | 11.56 | 0.772 |

### 分類模型

| 任務 | 模型 | 準確率 |
|------|------|--------|
| 時段分類 | DNN | ~100% |
| 週間/週末分類 | CNN | ~75% |
| 人流爆量預測 | RandomForest | F1=84% |
| 多標籤分類 | RandomForest | Joint=72% |
| 時空分類 | RandomForest | Acc=70% |

## 輸出結果

所有圖表與日誌檔案輸出至 `log/` 目錄：
- `01_grid_traffic_heatmap.png` - 人流熱力圖
- `02_*.png` - 視覺化分析圖
- `03_*.png` - 時間序列預測結果
- `04_*.png` - 分類模型結果
- `05_*.png` - 進階分類結果

訓練好的模型儲存於 `models/` 目錄。

## 詳細報告

完整分析報告請參閱 [ANALYSIS_REPORT.md](ANALYSIS_REPORT.md)
