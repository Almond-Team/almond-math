#pragma once
#include <algorithm>
#include <bit>
#include <cstdint>

namespace almond::math::numbers::codec
{
	[[nodiscard]] constexpr auto encode_bfloat(float x) noexcept -> std::uint32_t
	{
		const auto bits = std::bit_cast<std::uint32_t>(x);
		if ((bits & 0x7fffffffu) > 0x7f800000u)
			return 0x7fc0u;
		return (bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16;
	}

	[[nodiscard]] constexpr auto decode_bfloat(std::uint16_t code) noexcept -> float
	{
		return std::bit_cast<float>((code & 0x7fffu) > 0x7f80u ? 0x7fc00000u : std::uint32_t{code} << 16);
	}

	[[nodiscard]] constexpr auto encode_half(float x) noexcept -> std::uint32_t
	{
		const auto u = std::bit_cast<std::uint32_t>(x);
		const auto a = u & 0x7fffffffu, sign = (u >> 16) & 0x8000u;
		if (a > 0x7f800000u)
			return 0x7e00u;
		if (a >= 0x477ff000u)
			return sign | 0x7c00u;
		const auto e = a >> 23;
		if (e < 102)
			return sign;
		const auto shift = e < 113 ? 126 - e : 13;
		const auto m = (a & 0x7fffffu) | 0x800000u;
		auto q = m >> shift;
		const auto halfway = 1u << (shift - 1), rest = m & ((1u << shift) - 1);
		if (rest > halfway || (rest == halfway && (q & 1)))
			++q;
		return sign | (((std::max(e, 113u) - 113u) << 10) + q);
	}
	[[nodiscard]] constexpr auto decode_half(std::uint32_t code) noexcept -> float
	{
		const auto s = (code & 0x8000u) << 16, e = (code >> 10) & 31, m = code & 1023;
		if (e == 31)
			return std::bit_cast<float>(m ? 0x7fc00000u : s | 0x7f800000u);
		if (e == 0)
			return std::bit_cast<float>(s | std::bit_cast<std::uint32_t>(float(m) * 0x1p-24f));
		return std::bit_cast<float>(s | ((e + 112u) << 23) | (m << 13));
	}
} // namespace almond::math::numbers::codec
