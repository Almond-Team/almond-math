"""Summarize resident Vulkan timestamps after three warmups."""
import statistics
import sys
from pathlib import Path

lines = Path(sys.argv[1]).read_text().splitlines()
if lines[-1] != "completed\tfft":
    raise ValueError("incomplete run")
print(next(line for line in lines if line.startswith("device\t")))
rows = {}
for i, line in enumerate(lines):
    if not line.startswith("spectrum\t"):
        continue
    a = line.split("\t")
    key = (*map(int, a[3:6]), int(a[7]))
    row = rows.setdefault(key, {})
    if a[21] != "1" or a[2] in row:
        raise ValueError(line)
    timings = [s.split("\t") for s in lines[i+2:i+20]]
    if [int(s[1]) for s in timings if s[0] == "sample"] != list(range(18)):
        raise ValueError(key)
    samples = [float(s[-1]) for s in timings[3:]]
    if not all(0 < t < float("inf") for t in samples):
        raise ValueError("GPU timestamps")
    row[a[2]] = (statistics.median(samples), float(a[16]))
if len(sys.argv) > 2 and sys.argv[2] == "real-lines":
    expected = {(n, 1, 1, k) for n in (2048, 3072, 3840, 4096, 8192, 16384, 65536) for k in (1, 2)}
    if set(rows) != expected:
        raise ValueError("incomplete real-line matrix")
    print("shape kind VkFFT full unsplit balanced (us)")
    for (x, y, z, k), row in rows.items():
        unsplit = row.get("unsplit", (float("nan"),))[0]
        print(f"{x} {k} {row['glslang'][0]:.2f} {row['full'][0]:.2f} {unsplit:.2f} {row['ir'][0]:.2f}")
    sys.exit(0)

print("shape kind  VkFFT  narrow  default  ratio  L2 (us)")
for (x, y, z, k), row in rows.items():
    ref, small, main = [row[name][0] for name in ("glslang", "narrow", "ir")]
    print(f"{x}x{y}x{z} {k} {ref:.2f} {small:.2f} {main:.2f} {main/ref:.2f} {row['ir'][1]:.2e}")
shapes = [(n, 1, 1) for n in (1, 64, 4096, 65536, 1048576)]
shapes += [(1920, 1080, 1), (1009, 769, 1), (2048, 2048, 1), (128, 128, 128), (1024, 1024, 1)]
if set(rows) != {(*shape, k) for shape in shapes for k in range(3)}:
    raise ValueError("incomplete matrix")
