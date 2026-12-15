#!/bin/bash

# Create output directory with timestamp
OUTPUT_DIR="arch_analysis_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUTPUT_DIR"

echo "=========================================="
echo " Starting Architecture & Topology Analysis"
echo " Output directory: ./$OUTPUT_DIR"
echo "=========================================="

run_cmd() {
    local outfile="$1"
    local cmd="$2"
    
    echo -n "[*] Gathering $outfile... "
    if eval "$cmd" > "$OUTPUT_DIR/$outfile" 2>&1; then
        echo "Done"
    else
        echo "Failed or Command Not Found"
    fi
}

# 1. Topology & Hardware Hierarchy
if command -v lstopo-no-graphics &> /dev/null; then
    run_cmd "01_topology_summary.txt" "lstopo-no-graphics --of txt"
    run_cmd "01_topology_xml.xml" "lstopo-no-graphics --of xml"
elif command -v lstopo &> /dev/null; then
    run_cmd "01_topology_summary.txt" "lstopo --of txt"
else
    echo "lstopo not installed. Run: sudo apt install hwloc" > "$OUTPUT_DIR/01_topology_summary.txt"
    echo "[!] lstopo not found (install with: sudo apt install hwloc)"
fi

# 2. CPU Architecture Details
run_cmd "02_cpu_summary.txt" "lscpu"
run_cmd "02_cpu_proc_info.txt" "cat /proc/cpuinfo"

# 3. Memory & NUMA Configuration
run_cmd "03_memory_free.txt" "free -h"
if command -v numactl &> /dev/null; then
    run_cmd "03_numa_hardware.txt" "numactl --hardware"
else
    run_cmd "03_numa_hardware.txt" "cat /proc/zoneinfo"
fi

# 4. GPU Resources
if command -v nvidia-smi &> /dev/null; then
    run_cmd "04_gpu_nvidia.txt" "nvidia-smi -q"
elif command -v rocm-smi &> /dev/null; then
    run_cmd "04_gpu_amd.txt" "rocm-smi --showall"
else
    echo "No dedicated NVIDIA/AMD tools detected." > "$OUTPUT_DIR/04_gpu_summary.txt"
fi

# 5. PCIe Bus & Devices
run_cmd "05_pcie_devices.txt" "lspci -nnvv"

# Generate master combined report
cat "$OUTPUT_DIR"/*.txt > "$OUTPUT_DIR/FULL_ARCHITECTURE_REPORT.txt" 2>/dev/null

echo "=========================================="
echo " Analysis Complete!"
echo " Results saved in: ./$OUTPUT_DIR/"
echo " Consolidated report: ./$OUTPUT_DIR/FULL_ARCHITECTURE_REPORT.txt"
echo "=========================================="