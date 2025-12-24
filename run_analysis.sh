#!/bin/bash
# 設置 CuDNN 路徑
export LD_LIBRARY_PATH=/user_data/1141/one_hit/.venv/lib/python3.11/site-packages/nvidia/cudnn/lib:/user_data/1141/one_hit/.venv/lib/python3.11/site-packages/nvidia/cublas/lib:$LD_LIBRARY_PATH

# 運行指定的 Python 腳本
/user_data/1141/one_hit/.venv/bin/python "$@"
