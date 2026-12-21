# Fourier transforms in an application command buffer

Use `gpu::fft::Plan::make` from `almond/math/gpu/fft.hpp`. The app retains the
device, memory, descriptor sets, pipelines, queue and synchronization. The
library describes the work. Neither Vulkan nor VkFFT is a core dependency.

1. Supply actual device limits and UUID, shape x,y,z (fastest first), batch,
   transform, normalization and views. Each stride counts logical values,
   real or complex. The default half spectrum has floor(x/2)+1 pairs. A
   shared real row needs twice this many floats and matching byte pitches.
   Request exact alias explicitly. Set a budget or inspect `workspace_bytes()`.
2. Allocate each live slot with the capacity and alignment in `lifetime`.
   Use the same allocation ID for aliased ranges. Check `validate` against
   actual ranges and current device limits before submitting. Bind at the
   declared byte offsets. Upload the immutable table once. Give concurrent
   submissions separate writable ranges, descriptor sets and status words.
3. For each pass, bind fft_blocks for Stockham and fft_transfer otherwise,
   in the supplied binding order. Use its 96-byte push constants, grid and
   64-wide groups. Insert storage buffer barriers for each dependency from
   an earlier pass using the indicated access masks and byte ranges. Map
   external edges to the actual producer and consumer stages. Handle queue
   ownership separately. Preserve the plan until the bindings are recorded
   and resources until execution completes.
4. Read `result()` and status by slot. Status bit 0 means nonfinite input,
   bit 1 a failed Hermitian check. Store is suppressed on error. A later
   shader must check status too. Trusted half spectra skip symmetry checks.
   Reuse recorded commands with unchanged resources. Restore destructive
   input before repeating an in-place operation.

[Example](../examples/fft_chain.hpp) doubles the input and quarters the result
using two extra compute passes. [Vulkan recording](../tests/gpu/fft_host.cpp)
and [device assertions](../tests/gpu/fourier_cases.cpp) cover 16, 65 and
4096 samples. There is one submission with no intervening host transfer.

## Offline reproduction

Prepare the SDK and pinned comparison sources per [providers](spectral-providers.md).
Use PowerShell 7 from the repository root.

```powershell
./tools/spectral/prepare.ps1 -Names VkFFT,pocketfft
almond build project --profile release-gpu --offline --non-interactive --format human --target almond-math-gpu-tests -- -j 4
almond build project --profile release-gpu-compare --offline --non-interactive --format human --target almond-math-gpu-tests -- -j 4
$pack = ./tools/gpu/build.ps1
./tools/gpu/test.ps1 -Profile release-gpu -Package $pack.Path -Validation -SdkLayersOnly
./tools/spectral/measure-fft.ps1 -Package $pack.Path -Test
```

[Environment and hashes](fft-gpu.json), [paired measurements](fft-gpu.csv)
and [control measurements](fft-controls.csv) use mapped dedicated buffers,
one Intel UHD queue and identical deterministic inputs. The host checks all
bins against independent complex FP64 pocketfft. Kind 0/1/2 denotes
C2C/R2C/C2R. Direction 1 is inverse. Norm 0/1/2/3 follows the enumeration
in spectral/fft/layout.hpp. Interior half-spectrum bins have energy weight
two. Relative L2 uses input energy with the analytic Parseval scale and
becomes absolute at zero. Phase uses bins above 0.001 of reference peak.
The limits are 8e-6 L2, 3e-5 × max(1,peak) absolute, 2e-5 energy relative
and 0.01 radians. Input seed 123456789, LCG constants 1664525 and
1013904223, high 24 bits. Also tested zero, constant, shifted impulse and
a single mode. All guarded allocations and descriptor/push layouts are checked.
Failure or absence of a peer invalidates the report. Raw logs remain in
build/spectral. Use -ReadOnlyLogs only with the same executable and package.

VkFFT 1.3.4 uses the same axis order and original real length. Its strides
are cumulative row, slab and batch pitches. Normalization is enabled for
inverse. Separate formatted input and output allow reuse. C2C length one
emits no VkFFT dispatch, so the identity requires a device copy. For long
1D inverse real transforms the adapter uses VkFFT in a padded temporary,
including both copies and barriers in every sample. These rows compare
complete device sequences, with adapters labelled identity or padded-scratch.
Native rows compare direct paths. In-place VkFFT may overwrite the last pair
of the destructive input when returning a shorter real row.

Times in microseconds. Setup includes recording, resources and compile.
Compile includes SPIR-V inspection and pipeline creation for almond, plan
initialization including GLSL JIT for VkFFT. Fresh instances have no explicit
pipeline cache. Driver caches were uncontrolled. First measures one complete
submission with mapped copies. After two warmups, fifteen resident runs
measure the GPU and host submit/wait separately. Readback follows the last
resident timestamp. Another fifteen measure the path with host memcpy and
flush/invalidation, including H2D and D2H. Quartiles use sorted indices
3/7/11. Timestamps use the low 36 bits modulo 2³⁶, 52.08333 ns per tick.
Missing valid bits produce unavailable timestamps. No host substitution.
Passes count dispatches and required copies. Allocations and peak bytes
count Vulkan memory objects, including guards and observed internal VkFFT
calls, excluding opaque pipeline and driver memory. Workspace covers plan
scratch on almond and resident auxiliary storage including LUTs on VkFFT.
Ratios divide VkFFT time by almond time. Values below one favor VkFFT.

The final run compared 100 common inputs and 386 timing series. Maximum
relative L2 was 2.86e-7 for almond and 3.95e-7 for VkFFT (rounded up).
For forward C2C 2²⁰, IR device medians in ms were 8.30 simple, 8.27 balanced
with separate phase, 7.96 simple fused and 7.94 balanced fused, versus
0.96 for VkFFT. At 1920×1080 direct IR took 113.96 ms versus 1.91 ms.
At 1009×769 it took 216.07 ms versus 2.43 ms. These measurements expose a
large performance gap, particularly on mixed radices and Bluestein. They
do not establish a portable scheduling threshold. Avoid using this Slang
implementation as a performance substitute for VkFFT on this device.

The last verification used the same GPU for all FFT rows. Other CPU checks
ran concurrently for part of the series. Use the quartiles and remeasure on
an idle target before setting policy. With -ReadOnlyLogs the script checks
the executable, package, FFT shader and raw log hashes of an existing
measurement. A changed build needs a new measurement.
