#!/bin/bash

echo "=== 安全检查模式 ==="
find . -type d -path '*/lightning_logs/version_*' | while read -r dir; do
    if [ -d "$dir/checkpoints" ]; then
        echo "[保留] $dir (包含checkpoints)"
    else
        echo "[删除] $dir (无checkpoints)"
    fi
done

read -p "确认删除标记为[删除]的目录吗？[y/N] " confirm
if [[ $confirm =~ ^[Yy]$ ]]; then
    echo "=== 开始删除 ==="
    find . -type d -path '*/lightning_logs/version_*' | while read -r dir; do
        if [ ! -d "$dir/checkpoints" ]; then
            echo "正在删除: $dir"
            rm -rf -- "$dir" || echo "[错误] 删除失败: $dir"
        fi
    done
    echo "操作完成"
else
    echo "操作已取消"
fi