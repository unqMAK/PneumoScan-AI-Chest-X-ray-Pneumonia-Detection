#!/bin/bash
# Run Pneumonia Detection App
cd "$(dirname "$0")"

echo "=============================================="
echo "  Pneumonia Detection — AI Chest X-ray App"
echo "=============================================="
echo ""
echo "Starting server on http://localhost:8000"
echo "Press Ctrl+C to stop"
echo ""

# Use conda env if available
if [ -d "/media/mak/Disk_2/XRAY_Research/Xray_research" ]; then
    eval "$(conda shell.bash hook 2>/dev/null)"
    conda activate /media/mak/Disk_2/XRAY_Research/Xray_research 2>/dev/null
fi

python main.py
