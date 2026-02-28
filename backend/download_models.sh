#!/bin/bash

echo "========================================"
echo "高级ASR模型下载工具"
echo "========================================"
echo ""

cd "$(dirname "$0")"

echo "检查Python环境..."
if ! command -v python3 &> /dev/null; then
    echo "错误: 未找到Python"
    echo "请先安装Python 3.8+"
    exit 1
fi

python3 --version
echo ""

echo "开始下载模型..."
echo ""

python3 download_models_detailed.py

if [ $? -ne 0 ]; then
    echo ""
    echo "下载失败！"
    echo "请检查:"
    echo "1. 网络连接"
    echo "2. 依赖包是否安装: pip install modelscope funasr"
    echo "3. 磁盘空间是否充足"
    exit 1
fi

echo ""
echo "========================================"
echo "下载完成！"
echo "========================================"
echo ""
