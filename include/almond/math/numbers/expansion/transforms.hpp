#pragma once

#include <cmath>
#include <expected>
#include <limits>

#include "almond/math/core/coefficient_traits.hpp"
#include "almond/math/core/fp_environment.hpp"

namespace almond::math::numbers::expansion
{
	enum class Error
	{
		environment,
		non_finite,
		order,
		exponent,
		capacity
	};
	enum class Product
	{
		split,
		fma
	};
	template <detail::SupportedCoefficient T>
	struct Pair
	{
		T high, low;
	};

	namespace eft
	{
		template <class T>
		[[nodiscard]] inline auto round(T value) noexcept -> T
		{
			const volatile T stored = value;
			return stored;
		}
		template <class T>
		[[nodiscard]] auto sum(T a, T b) noexcept -> Pair<T>
		{
			const T high = round(a + b);
			const T approx_b = round(high - a);
			const T approx_a = round(high - approx_b);
			return {high, round(round(a - approx_a) + round(b - approx_b))};
		}
		template <class T>
		[[nodiscard]] auto split(T a) noexcept -> Pair<T>
		{
			constexpr T splitter = std::same_as<T, double> ? T(0x1p27 + 1) : T(0x1p12 + 1);
			const T c = round(splitter * a);
			const T high = round(c - round(c - a));
			return {high, round(a - high)};
		}
		template <class T>
		auto check(T a, T b) noexcept -> std::expected<void, Error>
		{
			if (!fp::supported())
				return std::unexpected(Error::environment);
			if (!std::isfinite(a) || !std::isfinite(b))
				return std::unexpected(Error::non_finite);
			return {};
		}
	} // namespace eft

	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto two_sum(T a, T b) noexcept -> std::expected<Pair<T>, Error>
	{
		if (auto r = eft::check(a, b); !r)
			return std::unexpected(r.error());
		const auto result = eft::sum(a, b);
		if (!std::isfinite(result.high) || !std::isfinite(result.low))
			return std::unexpected(Error::exponent);
		return result;
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto two_diff(T a, T b) noexcept -> std::expected<Pair<T>, Error>
	{
		return two_sum(a, -b);
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto fast_two_sum(T a, T b) noexcept -> std::expected<Pair<T>, Error>
	{
		if (auto r = eft::check(a, b); !r)
			return std::unexpected(r.error());
		if (std::abs(a) < std::abs(b))
			return std::unexpected(Error::order);
		const T high = eft::round(a + b);
		if (!std::isfinite(high))
			return std::unexpected(Error::exponent);
		return Pair<T>{high, eft::round(b - eft::round(high - a))};
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto two_product(T a, T b, Product method = Product::split) noexcept -> std::expected<Pair<T>, Error>
	{
		if (auto r = eft::check(a, b); !r)
			return std::unexpected(r.error());
		if (!a || !b)
			return Pair<T>{};
		using L = std::numeric_limits<T>;
		const int ea = std::ilogb(a), eb = std::ilogb(b);
		// The exact product is a multiple of 2^(ea+eb-2*(p-1)). Leave room for both split heads.
		constexpr int bottom = L::min_exponent + L::digits - 2;
		constexpr int split_limit = L::max_exponent - (L::digits + 1) / 2 - 3;
		if (ea + eb < bottom || ea + eb > L::max_exponent - 4 ||
		    (method == Product::split && (ea > split_limit || eb > split_limit)))
			return std::unexpected(Error::exponent);
		const T high = eft::round(a * b);
		if (method == Product::fma)
			return Pair<T>{high, std::fma(a, b, -high)};
		const auto x = eft::split(a), y = eft::split(b);
		const T r1 = eft::round(high - eft::round(x.high * y.high));
		const T r2 = eft::round(r1 - eft::round(x.low * y.high));
		const T r3 = eft::round(r2 - eft::round(x.high * y.low));
		return Pair<T>{high, eft::round(eft::round(x.low * y.low) - r3)};
	}
} // namespace almond::math::numbers::expansion
