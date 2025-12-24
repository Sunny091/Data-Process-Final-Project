"""
主程式：執行完整分析流程
"""

import subprocess
import sys
from pathlib import Path
from datetime import datetime

# 建立輸出資料夾
output_dir = Path('/user_data/1141/one_hit/output')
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

log_file = output_dir / f'run_all_analysis_log_{datetime.now().strftime("%Y%m%d_%H%M%S")}.txt'
sys.stdout = Logger(log_file)

def run_script(script_name):
    """執行 Python 腳本"""
    script_path = Path(__file__).parent / script_name
    print(f"\n{'='*70}")
    print(f"執行: {script_name}")
    print(f"{'='*70}")

    result = subprocess.run([sys.executable, str(script_path)],
                          capture_output=False,
                          text=True)
    return result.returncode == 0

if __name__ == "__main__":
    print("=" * 70)
    print("人流量分析完整報告 - 開始執行")
    print(f"執行時間: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # 優先使用 sklearn 版本（不需要 TensorFlow）
    # 如果安裝了 TensorFlow，可以使用 03_time_series_prediction.py 和 04_classification_model.py
    scripts = [
        "01_data_exploration.py",
        "02_visualization_analysis.py",
        "03_time_series_sklearn.py",    # sklearn 版本
        "04_classification_sklearn.py"   # sklearn 版本
    ]

    for script in scripts:
        success = run_script(script)
        if not success:
            print(f"\n警告: {script} 執行失敗")

    print("\n" + "=" * 70)
    print("所有分析完成！")
    print("=" * 70)
    print("\n結果檔案位於 /user_data/1141/one_hit/output/")
    print("包含:")
    print("  - 01_grid_traffic_heatmap.png    (人流熱力圖)")
    print("  - 02_time_series_comparison.png  (時間序列比較)")
    print("  - 02_hourly_pattern.png          (小時週期模式)")
    print("  - 02_weekly_pattern.png          (週週期模式)")
    print("  - 02_traffic_distribution.png    (人流分布)")
    print("  - 03_data_quality_check.png      (資料品質檢查)")
    print("  - 03_lstm_base_results.png       (LSTM預測結果)")
    print("  - 03_parameter_experiments.png   (時間序列參數實驗)")
    print("  - 04_period_patterns.png         (時段模式)")
    print("  - 04_dnn_results.png             (DNN分類結果)")
    print("  - 04_spatial_samples.png         (空間樣本)")
    print("  - 04_cnn_results.png             (CNN分類結果)")
    print("  - 04_all_experiments.png         (所有分類實驗結果)")
