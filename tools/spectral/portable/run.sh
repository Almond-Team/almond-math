#!/usr/bin/env bash
# Run in the directory extracted from package-portable.ps1.
set -euo pipefail
sha256sum --quiet -c SHA256SUMS
for s in precise-column/ir/*.spv; do spirv-val --target-env vulkan1.2 "$s"; done
g++ -std=c++23 -O2 -pthread -DALMOND_TEST_VKFFT -Iinclude -Iproviders/VkFFT/vkFFT -Iproviders/pocketfft \
    -I/usr/include/glslang/Include -include algorithm -include cstdint -include cmath -include bit \
    tools/spectral/portable/main.cpp src/spectral/*.cpp src/interop/spirv/*.cpp tests/gpu/*.cpp tests/comparison/*.cpp \
    -lvulkan -lspirv-cross-core -Wl,--start-group -lSPIRV -lglslang -lMachineIndependent -lGenericCodeGen \
    -lOSDependent -lSPIRV-Tools-opt -lSPIRV-Tools -Wl,--end-group -o fft-portable
./fft-portable "$@" > portable.tsv
python3 tools/spectral/portable/report.py portable.tsv "${2:-forward}"
