#!/bin/bash
# 安全提示：这是一个强制终止命令，请谨慎使用！
echo "WARNING: This script will forcefully terminate ALL GPU-related processes."
echo "This may cause data loss and interrupt critical workloads."
read -p "Are you sure you want to continue? (y/N): " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]
then
    echo "Operation cancelled."
    exit 1
fi

# 1. 使用 nvidia-smi 获取运行着计算任务的进程PID
echo "Step 1: Finding processes with NVIDIA compute apps..."
SMI_PIDS=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u)

# 2. 使用 lsof 获取所有打开了 /dev/nvidia 设备的进程PID
echo "Step 2: Finding processes holding NVIDIA device files..."
LSOF_PIDS=$(lsof -t /dev/nvidia* 2>/dev/null | sort -u)

# 3. 合并两个列表，去重，并过滤掉空值和非数字值
echo "Step 3: Merging and filtering PIDs..."
# 使用 printf 将PID列表转换为一行一个，然后合并、排序、去重
ALL_PIDS=$(printf "%s\n%s" "$SMI_PIDS" "$LSOF_PIDS" | \
           grep -E '^[0-9]+$' | \
           sort -un | \
           tr '\n' ' ')  # 转回一行，用空格分隔，方便后续xargs处理

# 检查是否找到了任何进程
if [ -z "$ALL_PIDS" ]; then
    echo "No GPU-related processes found. System is clean."
    exit 0
fi

echo "The following PIDs will be terminated:"
# 为了更好地显示，重新格式化PID列表
echo "$ALL_PIDS" | tr ' ' '\n'
echo

# 4. 强制终止所有找到的进程
echo "Step 4: Killing processes..."
echo $ALL_PIDS | xargs -r kill -9

# 5. 二次检查：等待一秒，然后检查是否还有残留进程
sleep 1
REMAINING_PIDS=$(lsof -t /dev/nvidia* 2>/dev/null)
if [ -n "$REMAINING_PIDS" ]; then
    echo "Warning: Some processes are still hanging on. Force cleaning..."
    echo $REMAINING_PIDS | xargs -r kill -9
    # 最终检查
    sleep 0.5
    if lsof /dev/nvidia* >/dev/null 2>&1; then
        echo "Error: Some processes still refuse to die. You may need to reboot."
        exit 1
    else
        echo "All processes successfully terminated on second attempt."
    fi
else
    echo "All GPU-related processes have been successfully terminated."
fi

echo "Cleanup complete."
# lsof /dev/nvidia* 查看隐藏的进程