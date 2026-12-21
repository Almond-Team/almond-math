#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>

#include "almond/math/geometry/detail/determinant.hpp"
#include "almond/math/numbers/expansion/expansion.hpp"

namespace almond::math::geometry::predicate_detail
{
	template <std::size_t D>
	using OrientationInput = std::array<std::array<Difference, D>, D>;

	enum class SignPath
	{
		filtered,
		expansion,
		integer
	};
	struct SignResult
	{
		int sign;
		SignPath path;
	};

	template <std::size_t D>
	inline constexpr std::size_t capacity = D == 2 ? 16 : 192;

	template <std::size_t D>
	requires(D == 2 || D == 3)
	[[nodiscard]] auto integer_sign(const OrientationInput<D>& matrix) noexcept -> SignResult
	{
		if constexpr (D == 2)
		{
			const auto value =
				matrix[0][0].exact() * matrix[1][1].exact() - matrix[0][1].exact() * matrix[1][0].exact();
			return {value.sign(), SignPath::integer};
		}
		else
			return {exact_triple(matrix[0], matrix[1], matrix[2]).sign(), SignPath::integer};
	}

	template <std::size_t D>
	[[nodiscard]] auto expansion_domain(const OrientationInput<D>& m) noexcept -> bool
	{
		if (!fp::supported())
			return false;
		for (const auto& row : m)
			for (const auto& d : row)
				for (double x : {d.a, d.b})
				{
					if (!comfortably_normal(x))
						return false;
				}
		return true;
	}

	template <std::size_t N, std::size_t D>
	requires(D == 2 || D == 3)
	[[nodiscard]] auto refine(const OrientationInput<D>& m) noexcept -> SignResult
	{
		if (!expansion_domain(m))
			return integer_sign(m);
		namespace ex = numbers::expansion;
		using E = ex::Expansion<double, N>;
		std::array<std::array<std::array<double, 2>, D>, D> parts{};
		for (std::size_t i = 0; i < D; ++i)
			for (std::size_t j = 0; j < D; ++j)
			{
				const auto [a, b] = m[i][j];
				const auto pair = ex::two_diff(a, b);
				if (!pair)
					return integer_sign(m);
				parts[i][j] = {pair->low, pair->high};
			}
		E result;
		std::array<std::size_t, D> order{};
		for (std::size_t i = 0; i < D; ++i)
			order[i] = i;
		do
		{
			int parity = 1;
			for (std::size_t i = 0; i < D; ++i)
				for (std::size_t j = i + 1; j < D; ++j)
					if (order[j] < order[i])
						parity = -parity;
			for (unsigned mask = 0; mask < (1u << D); ++mask)
			{
				const auto part = [&](std::size_t i)
				{
					return parts[i][order[i]][(mask >> i) & 1u];
				};
				if (!part(0) || !part(1) || (D == 3 && !part(2)))
					continue;
				auto term = E{}.add(parity * part(0));
				for (std::size_t i = 1; i < D && term; ++i)
					term = term->scale(part(i));
				if (!term)
					return integer_sign(m);
				auto total = result.add(*term);
				if (!total)
					return integer_sign(m);
				result = *total;
			}
		}
		while (std::next_permutation(order.begin(), order.end()));
		return {result.sign(), SignPath::expansion};
	}

	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto original(T x) noexcept -> double
	{
		if constexpr (std::same_as<T, float>)
		{
			const auto raw = std::bit_cast<std::uint32_t>(x);
			// An ordinary cast from binary32 can erase a subnormal when DAZ is enabled.
			if ((raw & 0x7f800000u) == 0)
			{
				const auto v = double(raw & 0x7fffffu) * 0x1p-149;
				return raw >> 31 ? -v : v;
			}
		}
		return static_cast<double>(x);
	}

	template <std::size_t D>
	requires(D == 2 || D == 3)
	[[nodiscard]] auto adaptive_sign(const OrientationInput<D>& m) noexcept -> SignResult
	{
		if (!expansion_domain(m))
			return integer_sign(m);
		double value = 0, permanent = 0;
		if constexpr (D == 2)
		{
			const auto positive = m[0][0].value() * m[1][1].value();
			const auto negative = m[0][1].value() * m[1][0].value();
			value = positive - negative;
			permanent = std::abs(positive) + std::abs(negative);
		}
		else
		{
			for (std::size_t i = 0; i < 3; ++i)
			{
				const auto j = (i + 1) % 3, k = (i + 2) % 3;
				const auto x = m[0][i].value();
				const auto positive = (x * m[1][j].value()) * m[2][k].value();
				const auto negative = (x * m[1][k].value()) * m[2][j].value();
				value += positive - negative;
				permanent += std::abs(positive) + std::abs(negative);
			}
		}
		// A degree-three term has three subtractions, two products and at most four additions on its path.
		if (std::abs(value) > 0x1p-46 * permanent)
			return {value > 0 ? 1 : -1, SignPath::filtered};
		return refine<capacity<D>>(m);
	}
} // namespace almond::math::geometry::predicate_detail
