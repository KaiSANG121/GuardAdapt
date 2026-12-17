#!/usr/bin/env bash
set -euo pipefail

# 第三视角相机 (/dev/cam_third, 32e6:9221): 手动曝光 + 手动白平衡 (消除偏黄与闪烁)
v4l2-ctl -d /dev/cam_third \
  -c power_line_frequency=1 \
  -c auto_exposure=1 \
  -c exposure_time_absolute=60 \
  -c white_balance_automatic=0 \
  -c white_balance_temperature=3000

# 腕部相机 (/dev/cam_wrist, 32e6:9005): 手动曝光 (该型号关闭自动白平衡会触发固件偏绿 bug，故保持 auto WB)
v4l2-ctl -d /dev/cam_wrist \
  -c power_line_frequency=1 \
  -c auto_exposure=1 \
  -c exposure_time_absolute=58 \
  -c white_balance_automatic=1

echo "=== /dev/cam_third locked controls ==="
v4l2-ctl -d /dev/cam_third --get-ctrl=power_line_frequency,auto_exposure,exposure_time_absolute,white_balance_automatic,white_balance_temperature
echo "=== /dev/cam_wrist locked controls ==="
v4l2-ctl -d /dev/cam_wrist --get-ctrl=power_line_frequency,auto_exposure,exposure_time_absolute,white_balance_automatic
