# Portable Vulkan FFT comparison

Use this harness to compare schedules on a second device. The application
keeps control of Vulkan. Only the test executable allocates device memory,
uploads the phase tables, records commands and waits for completion.

## Build the package

After preparing the [pinned providers](spectral-providers.md) and compiling
the [FFT shaders](device-fourier.md#offline-reproduction), run

```powershell
./tools/spectral/package-portable.ps1 -Package $pack.Path
```

Record the printed SHA-256 separately. The ZIP contains the selected C++
sources and their local includes, four precise-column IR SPIR-V files, the
two reference providers with licenses, a build script and SHA256SUMS.
It needs no repository access or shader compiler on the second machine.
VkFFT uses the target system's glslang libraries to compile its own GLSL.

## Linux reproduction

Use a hardware Vulkan ICD with timestamps. The tested Ubuntu environment
had GCC 13, Python 3, libvulkan-dev, vulkan-tools, glslang-dev, spirv-tools
and libspirv-cross-c-shared-dev. Verify the archive against the hash from
the packaging machine before extracting. In the extracted directory run

```bash
vulkaninfo --summary
bash tools/spectral/portable/run.sh
cp portable.tsv trial0.tsv
for i in 1 2 3; do
    order=forward
    if (( i % 2 )); then order=reverse; fi
    ./fft-portable "" "$order" > "trial$i.tsv" || exit 1
    python3 tools/spectral/portable/report.py "trial$i.tsv" || exit 1
done
./fft-portable "" real-lines > lines.tsv
python3 tools/spectral/portable/report.py lines.tsv real-lines
```

Check the printed device name and UUID. Pass a device UUID in place of
the empty string to select a specific GPU. In the Windows comparison build,
use `--fft=portable`, `--fft=portable-reverse` or `--fft=real-lines`.
The last mode compares dense real transforms over seven lengths. It omits
the single-group alternative when the configured capacity is insufficient.

### Colab setup used for the T4

The hosted session exposed CUDA and the NVIDIA driver 580.82.07 but lacked
a Vulkan ICD. These steps were specific to that temporary Ubuntu x86-64
environment. When the hardware is already visible to Vulkan, skip this
setup. Do not mix driver versions or accept a software device.

1. Check `nvidia-smi --query-gpu=name,driver_version --format=csv`.
   Install the build packages above inside the temporary runtime.
2. Use the [NVIDIA package index](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/Packages.gz)
   to locate libnvidia-gl-580, libnvidia-gpucomp-580 and libnvidia-common-580
   matching 580.82.07. Verify the SHA-256 of each .deb against the index.
   Extract each with `dpkg-deb -x FILE.deb icd` into the same scratch directory.
   Leave the kernel driver untouched.
3. For this headless runtime, select the EGL entry in a private copy of
   the ICD manifest. Set these variables for both vulkaninfo and the tests.
   When starting a new notebook cell, pass the environment to the subprocess
   again. Shell exports are local to the cell.

```bash
lib="$PWD/icd/usr/lib/x86_64-linux-gnu"
export LD_LIBRARY_PATH="$lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
sed "s@libGLX_nvidia.so.0@$lib/libEGL_nvidia.so.0@" \
    icd/usr/share/vulkan/icd.d/nvidia_icd.json > libEGL_nvidia.json
export VK_ICD_FILENAMES="$PWD/libEGL_nvidia.json"
vulkaninfo --summary
```

## Measurement

For each of ten shapes, run C2C forward (kind 0), R2C (1) and C2R (2).
Run VkFFT (`glslang`), the 1024-pair contiguous cap (`narrow`) and the
2048-pair cap (`ir`) in that order on trials 0 and 2, in reverse on 1 and 3.
The narrow cap still permits the short-line kernel. Some shapes use identical
plans under both caps. Each run checks every bin against FP64 pocketfft
with the [same error limits](device-fourier.md#offline-reproduction) as the
Intel suite. Buffers, tables and guards reside on the device. Host staging
is outside GPU timestamps. The C2R adapter copies required by VkFFT stay
inside its timed sequence.

Discard three submissions per series. Sort the remaining 15 resident
timestamp intervals and retain indices 3, 7 and 11. Individual trial
medians and quartiles are in [fft-t4.csv](fft-t4.csv). The table below
uses the median of the four medians for each implementation separately.
Ratios divide almond time by VkFFT time. Check trial variability before
attributing any difference to the algorithm.

## Tesla T4 results in Colab

The T4 completed 360 timing series and 50 extra real-line comparisons.
For the 360 series the maximum relative L2 was 2.86e-7 or less for the
2048 cap, 2.89e-7 or less for the 1024 cap and 6.12e-7 or less for VkFFT.
All times below are microseconds. The ratio is marked variable when the
largest trial median exceeded 1.5 times the smallest for either VkFFT or
the 2048 cap. This descriptive cutoff flags unstable ratios. All four
trials still contribute to each displayed time.

| Shape | Kind | VkFFT | Cap 1024 | Cap 2048 | 2048 / VkFFT |
|---|---|---:|---:|---:|---:|
| 1 | C2C | 1.63 | 7.47 | 7.63 | 4.68× |
| 1 | R2C | 6.80 | 7.23 | 7.04 | 1.04× |
| 1 | C2R | 6.80 | 7.23 | 7.06 | 1.04× |
| 64 | C2C | 9.84 | 11.20 | 11.20 | 1.14× |
| 64 | R2C | 10.14 | 11.33 | 11.50 | variable |
| 64 | C2R | 9.78 | 11.01 | 10.98 | 1.12× |
| 4096 | C2C | 14.53 | 21.18 | 21.18 | variable |
| 4096 | R2C | 14.26 | 30.50 | 30.51 | variable |
| 4096 | C2R | 15.94 | 31.17 | 31.09 | variable |
| 65536 | C2C | 28.02 | 38.05 | 37.76 | variable |
| 65536 | R2C | 34.78 | 48.90 | 48.80 | 1.40× |
| 65536 | C2R | 49.28 | 49.65 | 49.68 | 1.01× |
| 2²⁰ | C2C | 320.82 | 600.62 | 600.38 | 1.87× |
| 2²⁰ | R2C | 274.54 | 489.30 | 489.01 | variable |
| 2²⁰ | C2R | 3356.98 | 5344.59 | 5346.32 | variable |
| 1920×1080 | C2C | 464.22 | 713.66 | 5143.54 | variable |
| 1920×1080 | R2C | 367.87 | 596.99 | 671.79 | variable |
| 1920×1080 | C2R | 475.07 | 868.66 | 798.69 | 1.68× |
| 1009×769 | C2C | 1165.22 | 5207.31 | 1718.46 | variable |
| 1009×769 | R2C | 414.85 | 1762.93 | 1012.14 | 2.44× |
| 1009×769 | C2R | 418.32 | 1758.59 | 1014.46 | variable |
| 2048² | C2C | 1479.50 | 2195.23 | 2178.19 | variable |
| 2048² | R2C | 615.06 | 3529.34 | 3558.40 | variable |
| 2048² | C2R | 1185.66 | 3552.37 | 3545.04 | 2.99× |
| 128³ | C2C | 1674.37 | 2094.24 | 2093.42 | 1.25× |
| 128³ | R2C | 1006.80 | 1735.71 | 1735.81 | 1.72× |
| 128³ | C2R | 1036.42 | 1746.46 | 1743.57 | 1.68× |
| 1024² | C2C | 664.51 | 1194.03 | 1195.01 | 1.80× |
| 1024² | R2C | 454.38 | 954.74 | 951.78 | 2.09× |
| 1024² | C2R | 454.29 | 950.77 | 948.50 | 2.09× |

For 2²⁰ C2C the four almond medians ranged from 599.74 to 600.96 µs.
At 1920×1080 C2C the 2048-cap medians ranged from about 618 to
9866 µs. VkFFT also had an outlier over 6600 µs. Both high almond times occurred when almond ran first. Clock changes
and scheduling were not controlled. The four series cannot establish
a preferred schedule for that case.
At 1009×769 R2C the wide path reduced the median from 1763 to 1012 µs
while VkFFT took 415 µs. The largest repeatable gap on a large shape
was 2048² C2R. Separate real packing and extra memory passes still matter.

### Where the devices differ

For C2C at 2²⁰, 1920×1080 and 2048², VkFFT used three dispatches on Intel
and two on T4. At 1009×769 it used four on Intel and two on T4. The almond
plans used four, four, four and five respectively on both devices, counting
the status reset. At 2048² C2R the T4 recorded seven passes for almond and
three for VkFFT. That makes merging half-spectrum reconstruction with
the adjoining transform a candidate for another measurement. The counts
alone cannot tell how much time would be saved.

### Single real lines

The [separate sweep](fft-real-lines.csv) ran once per GPU with the same
staging policy. Compare variants within this sweep. Absolute times in the
T4 cloud session varied considerably across runs, including the 4096
case. The extra dispatch increased parallelism for the half-length
transform. For 4096 C2R the single-group and balanced medians were
30.36 and 24.37 µs on Intel, 96.19 and 91.04 µs on T4. At 2048 C2R
they were 38.70 and 21.25 µs on Intel, 19.90 and 21.82 µs on T4.
At 3072 the single group was also faster on T4. The balanced default
keeps the larger Intel gains. Applications can set `balanced=false`
for one line or compare `compact_real=false` on their hardware.

The uploaded ZIP had SHA-256
`baf070b014ab2c24828328ef94607c4cafd0049dc1556cb19b6c643302350a67`.
The four raw trials, real-line log and matching input manifest returned
from Colab had archive SHA-256
`777ad5810ec016b4431e08c084b00f48957407288e348d64c40a83314ddfbb12`.
The original ZIPs are local build outputs. Newly packaged ZIPs can differ
in file metadata. Verify the SHA256SUMS manifest as well.
