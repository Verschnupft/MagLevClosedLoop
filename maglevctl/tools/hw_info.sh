#!/bin/sh
# Hardware and software of the machine that runs maglevctl, for the thesis: sh tools/hw_info.sh > hw_info.txt
echo "date: $(date -Iseconds)"
echo "host: $(uname -n), kernel $(uname -r) $(uname -m)"
[ -r /etc/os-release ] && . /etc/os-release && echo "os: $PRETTY_NAME"
echo "cpu: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ *//'), $(nproc) threads"
echo "memory: $(grep MemTotal /proc/meminfo | awk '{printf "%.1f GB", $2 / 1048576}')"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,driver_version,memory.total,clocks.max.sm --format=csv,noheader | sed 's/^/gpu: /'
    nvidia-smi | grep -o 'CUDA Version: [0-9.]*' | sed 's/^/driver /'
else
    echo "gpu: nvidia-smi not found"
fi
for lib in libnvinfer.so libcudart.so libonnxruntime.so; do
    f=$(ldd "$(dirname "$0")/../build/libmaglevctl.so" 2>/dev/null | grep "$lib" | awk '{print $3}')
    [ -n "$f" ] && echo "$lib: $(readlink -f "$f")"
done
echo "compiler: $(g++ --version | head -1)"
echo "maglevctl: $(grep -o 'MLC_VERSION "[^"]*"' "$(dirname "$0")/../include/maglevctl.h"), git $(git -C "$(dirname "$0")" rev-parse --short HEAD 2>/dev/null)"
