#pragma once
#include <array>
#include <cstdint>
#if defined(_M_X64) || defined(_M_IX86)
#include <intrin.h>
#endif
namespace almond::math::batch::detail
{
	struct Cpu
	{
		bool avx{}, avx2{}, fma{}, bmi{}, bmi2{}, f16c{}, lzcnt{}, popcnt{};
		[[nodiscard]] constexpr auto wide_profile() const noexcept -> bool
		{
			return avx && avx2 && fma && bmi && bmi2 && f16c && lzcnt && popcnt;
		}
	};
	constexpr auto decode(unsigned ecx, unsigned ebx, unsigned extended, std::uint64_t state) noexcept -> Cpu
	{
		constexpr auto avx_mask = (1U << 27) | (1U << 28);
		const bool ready = (ecx & avx_mask) == avx_mask && (state & 6) == 6;
		return {ready,
		        ready && (ebx & 32) != 0,
		        ready && (ecx & (1U << 12)) != 0,
		        (ebx & 8) != 0,
		        (ebx & 256) != 0,
		        ready && (ecx & (1U << 29)) != 0,
		        (extended & 32) != 0,
		        (ecx & (1U << 23)) != 0};
	}
	inline auto detect_cpu() noexcept -> Cpu
	{
#if defined(_M_X64) || defined(_M_IX86)
		std::array<int, 4> r{};
		__cpuid(r.data(), 0);
		const auto last = r[0];
		if (last < 1)
			return {};
		__cpuid(r.data(), 1);
		const auto flags = static_cast<unsigned>(r[2]);
		const auto state = (flags & (1U << 27)) ? _xgetbv(0) : 0;
		unsigned extra = 0, extended = 0;
		if (last >= 7)
		{
			__cpuidex(r.data(), 7, 0);
			extra = static_cast<unsigned>(r[1]);
		}
		__cpuid(r.data(), static_cast<int>(0x80000000U));
		if (static_cast<unsigned>(r[0]) >= 0x80000001U)
		{
			__cpuid(r.data(), static_cast<int>(0x80000001U));
			extended = static_cast<unsigned>(r[2]);
		}
		return decode(flags, extra, extended, state);
#elif defined(__x86_64__) || defined(__i386__)
		return {static_cast<bool>(__builtin_cpu_supports("avx"))};
#else
		return {};
#endif
	}
	inline auto cpu() noexcept -> const Cpu&
	{
		static const Cpu features = detect_cpu();
		return features;
	}
} // namespace almond::math::batch::detail
