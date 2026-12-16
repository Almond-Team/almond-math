#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <expected>

#include "almond/math/linalg/vector_ops.hpp"

namespace almond::math::gpu
{
	namespace packing_detail
	{
		constexpr auto half(float x) -> std::uint32_t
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
		constexpr auto expand(std::uint32_t code) -> float
		{
			const auto s = (code & 0x8000u) << 16, e = (code >> 10) & 31, m = code & 1023;
			if (e == 31)
				return std::bit_cast<float>(m ? 0x7fc00000u : s | 0x7f800000u);
			if (e == 0)
				return std::bit_cast<float>(s | std::bit_cast<std::uint32_t>(float(m) * 0x1p-24f));
			return std::bit_cast<float>(s | ((e + 112u) << 23) | (m << 13));
		}
		inline auto fold(std::array<float, 2> v) -> std::array<float, 2>
		{
			return {(1 - std::abs(v[1])) * (v[0] < 0 ? -1.f : 1.f), (1 - std::abs(v[0])) * (v[1] < 0 ? -1.f : 1.f)};
		}
	} // namespace packing_detail
	[[nodiscard]] constexpr auto pack_half2x16(std::array<float, 2> v) -> std::uint32_t
	{
		return packing_detail::half(v.front()) | (packing_detail::half(v.back()) << 16);
	}
	[[nodiscard]] constexpr auto unpack_half2x16(std::uint32_t word) -> std::array<float, 2>
	{
		return {packing_detail::expand(word), packing_detail::expand(word >> 16)};
	}
	enum class Normalization
	{
		unorm,
		snorm
	};
	template <std::size_t N>
	requires(N == 2 || N == 4)
	[[nodiscard]] auto pack_normalized(const std::array<float, N>& v, Normalization mode)
		-> std::expected<std::uint32_t, NumericError>
	{
		constexpr unsigned b = 32 / N, mask = (1u << b) - 1;
		const auto limit = mode == Normalization::unorm ? mask : mask >> 1;
		std::uint32_t word = 0;
		for (unsigned i = 0; i < N; ++i)
		{
			if (!std::isfinite(v.at(i)))
				return std::unexpected(NumericError::non_finite);
			// FP64 holds all bits of the FP32 significand times a 16-bit integer.
			const auto x = std::clamp<double>(v.at(i), mode == Normalization::unorm ? 0. : -1., 1.) * limit;
			auto q = static_cast<int>(std::floor(x));
			const auto remainder = x - q;
			if (remainder > .5 || (remainder == .5 && (q & 1)))
				++q;
			word |= (static_cast<unsigned>(q) & mask) << (i * b);
		}
		return word;
	}
	template <std::size_t N>
	requires(N == 2 || N == 4)
	[[nodiscard]] constexpr auto unpack_normalized(std::uint32_t word, Normalization mode) -> std::array<float, N>
	{
		constexpr unsigned b = 32 / N, mask = (1u << b) - 1;
		std::array<float, N> out{};
		for (unsigned i = 0; i < N; ++i)
		{
			const auto u = (word >> (i * b)) & mask;
			const int q = u > mask / 2 ? int(u) - int(mask + 1) : int(u);
			out.at(i) = mode == Normalization::unorm ? float(u) / mask : std::max(-1.f, float(q) / float(mask >> 1));
		}
		return out;
	}
	template <typename Frame>
	[[nodiscard]] auto pack_oct(const linalg::Vec3<float, Frame>& v) -> std::expected<std::uint32_t, NumericError>
	{
		const auto n = linalg::try_normalize(v);
		if (!n)
			return std::unexpected(n.error());
		const auto scale = std::abs(n->at({0})) + std::abs(n->at({1})) + std::abs(n->at({2}));
		std::array p{n->at({0}) / scale, n->at({1}) / scale};
		return pack_normalized(n->at({2}) < 0 ? packing_detail::fold(p) : p, Normalization::snorm);
	}
	template <typename Frame = void>
	[[nodiscard]] auto unpack_oct(std::uint32_t word) -> linalg::Vec3<float, Frame>
	{
		auto p = unpack_normalized<2>(word, Normalization::snorm);
		const auto z = 1 - std::abs(p[0]) - std::abs(p[1]);
		if (z < 0)
			p = packing_detail::fold(p);
		return *linalg::try_normalize(linalg::make_vec<float, Frame>(p[0], p[1], z));
	}
} // namespace almond::math::gpu
