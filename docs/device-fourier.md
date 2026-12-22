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
3. Bind four storage buffers in the supplied order, including status at
   binding 3. Use the pass grid, 96-byte push constants and the module
   selected by kernel and workgroup size in the table below.
   Insert storage buffer barriers for each dependency from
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

## Choosing the shader and specialization

| Kernel | Workgroup size | Module | Specialization key |
|---|---:|---|---|
| stockham | 64 | fft_blocks | block_constants() |
| stockham | 256 | fft_wide | block_constants() |
| short_line | 256 | fft_short | block_constants() |
| All other passes | 64 | fft_transfer | transfer_constants() |

Set `Limits::group_width` to the smaller of the device's maximum X size and
maximum invocation count. Use `contiguous=2048` to enable wide transforms
on capable devices. The public default is 1024. The recorder requests 2048
on both Intel and NVIDIA. The planner clamps this to 1024 below 256 lanes
and falls back for unsupported factorizations. The shared memory budget
remains 16 KiB. No device ID selects a schedule.

The host can build a Vulkan pipeline for each distinct `pass.block_constants()`
on a Stockham pass. The [recorder](../tests/gpu/fft_host.cpp) checks the
interface on a bytecode cache miss, reuses each module across specializations
in a plan and binds the matching pipeline for each dispatch. The bounded
thread-local cache compares the full SPIR-V words and expected interface.
It caches validation only. Supply constant IDs 0 through 6 as
uint32 in array order. The shader, device, pipeline layout and tuple together
identify the pipeline. Retain the 96-byte push constants for every pass.
Twiddle offsets, input sizes and grid extents can change between dispatches.

```cpp
const auto key = pass.block_constants();
std::array<VkSpecializationMapEntry, 7> map{};
for (std::uint32_t i = 0; i < map.size(); ++i)
    map[i] = {i, i * 4u, 4};
const VkSpecializationInfo info{static_cast<std::uint32_t>(map.size()),
                                map.data(), sizeof(key), key.data()};
pipeline.stage.pSpecializationInfo = &info;
// Call vkCreateComputePipelines while key, map and info are alive.
```

| ID | Meaning |
|---|---|
| 0, 1 | Period of the axis transform and size of one local transform |
| 2, 3 | Product of earlier factors and stride along this axis |
| 4 | Bits 4–6 select inter-block phase, local inverse sign and chirp spectrum. Bits 8–11 select validation, publication, chirp input and chirp output |
| 5 | Register radices, four bits each, least significant first |
| 6 | Local transforms per workgroup |

The short shader consumes IDs 0, 4 and 5, with all transform flags at ID 4.
For transfer pipelines use the five uint32 values returned by
`transfer_constants()` at IDs 0–4. These encode the opcode, shape and
invariant options for real transforms. Specialization is optional. The
measurements use specialized pipelines. Deploy the planner and shaders
together. Retain the pipelines and reuse recorded work to amortize compilation.

## Why the schedule changed

[VkFFT](https://github.com/DTolm/VkFFT#readme) is a header-only C library
under the [MIT license](https://github.com/DTolm/VkFFT/blob/master/LICENSE).
Its [Vulkan backend](https://github.com/DTolm/VkFFT/blob/066a17c17068c0f11c9298d848c2976c71fad1c1/vkFFT/vkFFT/vkFFT_PlanManagement/vkFFT_API_handles/vkFFT_CompileKernel.h#L162-L235)
generates compute GLSL and compiles it with glslang at plan creation. A Slang
backend would need its own code generation, memory declarations, synchronization
and compilation path. The existing [scheduler adaptation](../third_party/vkfft-scheduler/NOTICE.md)
covers factor selection and padding. The new Slang code implements the
mathematical butterflies directly, with no VkFFT runtime or JIT dependency.

### What VkFFT generated

The optional `--fft=vkcode` mode retains VkFFT's generated GLSL outside
the timed runs. The following forward C2C workgroups came from the Intel
driver configuration. These choices can vary by device.

| Shape | VkFFT local X × Y in execution order | Observation |
|---|---|---|
| 2²⁰ | 32×8, 8×32, 32×8 | Tiled columns and shared twiddle loads |
| 1920×1080 | 192×1, 42×6, 32×6 | Ten values per first-pass lane, 1936 shared pairs |
| 2048² | 256×1, 64×4, 32×8 | Eight register values per first-pass lane, 2176 shared pairs |
| 128³ | 8×16, 16×16, 16×16 | Multiple neighboring lines per group |
| 1009×769 | 73×1, 64×4, 32×8, 64×4 | Rader permutation table for the length-1009 axis |

VkFFT generates straight-line register arithmetic, fused multiply-adds,
padded shared arrays and a different workgroup geometry per stage. The
Slang schedule uses two fixed workgroup widths. Its wide variant holds
up to 2048 complex values in one shared bank. First and last stages can
run multiple butterflies per lane. Interior stages read the entire group
before overwriting it, which limits the eligible radix orders. A 2176-pair
array would exceed the 16 KiB target. For strided 512 and 1024 axes the
balanced plan uses smaller factors to access adjacent columns together.

The [separate pass profile](fft-passes.csv) uses the median of nine resident
measurements after three discarded submissions. Timestamps at the end of each
dispatch include incoming synchronization and may affect scheduling. Use
full-transform timings below for comparison with VkFFT.

* At 1920×1080 the original four Stockham passes alone took about 17.7, 29.4,
  25.2 and 42.7 ms. For a 30-point block the radix-5 stage used six lanes
  out of 64. Each output repeated a sum over all five terms, including
  phase indexing and shared-memory loads. Packing ten blocks per group
  makes that stage use 60 lanes. The current plan retains this grouping for the last axis.
* [Register butterflies](../shaders/slang/almond/math/fft_local.slang)
  cover radices 2 through 9. The [block shader](../shaders/slang/fft/fft_blocks.slang)
  reads the first stage directly and writes the last directly. Intermediate
  banks interleave neighboring transforms. Partial groups suppress inactive
  work while all lanes reach the same barriers. The local sign is independent
  of the overall direction during Bluestein convolution.
* For 2²⁰, dispatching 256 × 64 × 64 spreads the strided work across
  neighboring columns. It beat 1024 × 1024 despite the extra dispatch.
  The balanced schedule applies this split only to large power-of-two
  pairs. The unbalanced variant remains available. The dense transfer path
  also avoids mapping linear indices back to four coordinates.
* At 1009×769 the new plan keeps Bluestein. Padded lengths 2025 and
  1568 fit the wide kernel. Fusion folds padding, chirp multiplication
  and extraction into four local transforms. Including reset there are
  five passes, down from fifteen. VkFFT's Rader path for 1009 instead
  works on length 1008. That smaller convolution remains an opportunity.
  Use `fuse_phase=false` to keep products separate.
* For dense C2C with at least 4096 elements and separate first and last
  Stockham passes, the first checks the input and the last scales and
  publishes after the status dependency. A single dense smooth line of
  up to 1024 elements can execute in one group when each stage fits.
  A scalar identity needs one transfer. Set `fuse_io=false` for explicit
  pack and store passes, as in the example chain.

## Real transforms

For one dense, even, smooth real line with at least 2048 samples, the
compact plan joins even and odd samples into a complex FFT of half
the length. The transfer shader handles the conjugate pairs, DC, Nyquist
and inverse gain. The logical size still determines normalization.
For a half-length that fits one group, balanced scheduling distributes
the work over smaller groups when the strided limit supports all factors.
See the [real-line sweep](fft-portable.md#single-real-lines) for both devices.

For dense multidimensional transforms with at least eight samples along x,
`Description::compact_real` defaults to true. Two neighboring spatial rows
form the real and imaginary parts of one complex transform. A transfer pass
(`Kernel::real_rows`) separates the two spectra using conjugate symmetry.
Only floor(x/2)+1 columns continue through y and z. C2R reverses the order,
combining the spectra after the other axes have returned to spatial rows.
Scaling still uses the original logical size.

A single odd final row has a zero partner. Multiple batches with an odd number
of rows each, pitched views and padded in-place storage take the full path.
Rows from different batches are never paired. Checked C2R validates the
input before publication on both paths. At 1920×1080 packing reduced plan
workspace from 33,177,604 to 16,606,084 bytes in each direction. The extra
dispatch can cost more than it saves on small transforms. Set
`compact_real=false` to benchmark the full path on a target device.

## Offline reproduction

Prepare the SDK and pinned comparison sources per [providers](spectral-providers.md).
Use PowerShell 7 from the repository root.

```powershell
./tools/spectral/prepare.ps1 -Names VkFFT,pocketfft
almond build project --profile release-gpu --offline --non-interactive --format human --target almond-math-gpu-tests -- -j 4
almond build project --profile release-gpu-compare --offline --non-interactive --format human --target almond-math-gpu-tests -- -j 4
$pack = ./tools/gpu/build.ps1
./tools/gpu/test.ps1 -Profile release-gpu -Package $pack.Path -Validation -SdkLayersOnly
$exe = './build/almond/xmake/profile-release-gpu-compare/artifacts/bin/almond-math-gpu-tests.exe'
& $exe $pack.Path --fft=tiles
& $exe $pack.Path --fft=real
& $exe $pack.Path --fft=real-lines
& $exe $pack.Path --fft=profile
& $exe $pack.Path --fft=vkcode > build/spectral/fft-vkcode.tsv
git show bf35838:docs/fft-gpu.csv | Set-Content build/spectral/fft-bf35838.csv
./tools/spectral/measure-fft.ps1 -Package $pack.Path -Test -Baseline build/spectral/fft-bf35838.csv
```

The baseline is optional. The extra verification modes cover 44 combinations
of specialized and generic execution and 28 full versus paired real transforms.
The pass profile is separate from the paired timing run.
See [portable Vulkan comparison](fft-portable.md) for a Linux package
and the Tesla T4 measurements.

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

## Results on Intel UHD Graphics

The [comparison with bf35838](fft-comparison.csv) and the
[incremental comparison](fft-incremental.csv) use the same 100 shared
inputs. The previous column is the earlier working-tree implementation
with register butterflies, packed rows and separate pack/store passes.
The baseline is the report in bf35838. Both were measured on the same
device and driver. The current almond and VkFFT series share a run.
The tables select the IR variant with balanced scheduling and fusion
enabled, without explicit transpose. No fastest-of-variants selection.

Resident medians in milliseconds, speedup over the previous implementation.
The CSV files use microseconds, except for compilation columns in milliseconds.
Their almond/VkFFT ratio is the reciprocal of deviceRatio in fft-gpu.csv.

| Transform | Shape | bf35838 | Previous | Current | VkFFT | Previous / current |
|---|---|---:|---:|---:|---:|---:|
| C2C forward | 2²⁰ | 7.945 | 2.336 | 1.801 | 0.945 | 1.30× |
| C2C forward | 1920×1080 | 113.960 | 5.130 | 3.814 | 1.805 | 1.34× |
| C2C forward | 1009×769 | 216.071 | 9.323 | 4.682 | 2.500 | 1.99× |
| C2C forward | 2048² | 141.042 | 9.714 | 6.282 | 3.669 | 1.55× |
| C2C forward | 128³ | 25.221 | 3.816 | 3.289 | 1.650 | 1.16× |
| R2C | 2²⁰ | 8.070 | 2.318 | 1.173 | 0.501 | 1.98× |
| C2R | 2²⁰ | 8.139 | 2.471 | 1.219 | 0.942 | 2.03× |
| R2C | 1920×1080 | 115.259 | 2.735 | 2.393 | 0.841 | 1.14× |
| C2R | 1920×1080 | 116.006 | 2.795 | 2.388 | 0.945 | 1.17× |
| R2C | 1009×769 | 216.547 | 4.519 | 2.639 | 0.968 | 1.71× |
| C2R | 1009×769 | 216.197 | 4.506 | 2.499 | 0.979 | 1.80× |

All 386 timing series passed the original tolerances. Maximum relative L2
was below 2.86e-7 for almond and 3.95e-7 for VkFFT. All 100 canonical
medians improved over bf35838 and 99 improved over the previous version.
The exception was inverse C2C of length 65537. Its median went from
769.58 to 770.62 µs (+0.14%). The interquartile intervals overlap
(765.94–773.07 and 752.97–792.29 µs). The run does not resolve a
reproducible slowdown there. The 4096 C2R median went from 29.90 to
24.74 µs after distributing the packed transform across groups.

The median of the 100 almond/VkFFT ratios was 2.06. VkFFT was faster
in 97 cases. Almond led on both scalar C2C directions and 65536 C2R.
These include the identity and padded-scratch adapters described above.
For 1920×1080 C2C the pass count fell from seven to four, including reset.
VkFFT uses three. Device-only timings exclude the mapped host exchange.
Including exchange, that transform took 132.73 ms against 111.95 ms
for VkFFT in this run.

For 1920×1080 forward C2C, observed SPIR-V validation and pipeline creation
fell from 99.94 to 1.51 ms. VkFFT initialization took 434.58 ms. These
observations include the test harness, repeated bytecode and uncontrolled
driver caches. The first pipeline compilation for a new specialization
can be much slower. Retain the application pipelines for repeated use.

With `-ReadOnlyLogs` the script checks executable, package, FFT shader and raw
log hashes before processing existing measurements. A changed build needs a
new measurement.
