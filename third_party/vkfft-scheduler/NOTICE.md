# VkFFT planner provenance

The comparison build consumes the unmodified Vulkan backend of [VkFFT v1.3.4](https://github.com/DTolm/VkFFT/tree/066a17c17068c0f11c9298d848c2976c71fad1c1). The archive, SDK and source checksums are recorded in [sources.json](../../tools/spectral/sources.json) and [vkfft.json](../../tools/spectral/vkfft.json). The scheduler source has SHA-256 `9B37B786A70CD416BE468E637D21BF463AD307E98B6217B2C0149878460E5809`. Its copyright starts in 2021. The repository [LICENSE](LICENSE) starts in 2020. The derived translation unit retains the file notice separately.

| Original at 066a17c1 | Local implementation in src/spectral/device_factors.cpp | Changes |
|---|---|---|
| [Scheduler lines 2413, 2436–2451](https://github.com/DTolm/VkFFT/blob/066a17c17068c0f11c9298d848c2976c71fad1c1/vkFFT/vkFFT/vkFFT_PlanManagement/vkFFT_HostFunctions/vkFFT_Scheduler.h#L2413-L2451) | padding | Check 2N−1 and the caller limit before the search. Trial division uses only 2,3,5,7. After a bounded consecutive search, use the CPU product enumerator for the remaining gap. |
| [Scheduler lines 2722–2748](https://github.com/DTolm/VkFFT/blob/066a17c17068c0f11c9298d848c2976c71fad1c1/vkFFT/vkFFT/vkFFT_PlanManagement/vkFFT_HostFunctions/vkFFT_Scheduler.h#L2722-L2748) | split | Visit exact divisors in both orientations. Minimize distance between factors under separate contiguous and strided limits. Extend to additional stages by reserving the factors that only fit the first stage, then grouping the remainder. |

The allowed factors come from the Slang implementation. All lengths are unsigned sizes. No vendor tables, shader generator or runtime state are imported. The symbols live in a private header. Reproduce the pinned source check with `tools/spectral/check-vkfft.ps1`.
