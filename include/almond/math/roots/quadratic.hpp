#pragma once
#include <algorithm>
#include <array>

#include "almond/math/core/numeric_error.hpp"
#include "almond/math/numbers/expansion/expansion.hpp"
namespace almond::math::roots
{
	enum class RealSet
	{
		all,
		empty,
		simple,
		repeated,
		pair
	};
	template <detail::SupportedCoefficient T>
	struct Solutions
	{
		RealSet kind;
		T first{}, second{};
	};
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto linear(T a, T b) -> std::expected<Solutions<T>, NumericError>
	{
		if (!std::isfinite(a) || !std::isfinite(b))
			return std::unexpected(NumericError::non_finite);
		if (a == 0)
			return Solutions<T>{b == 0 ? RealSet::all : RealSet::empty};
		const T x = -b / a;
		if (!std::isfinite(x) || (x == 0 && b != 0))
			return std::unexpected(NumericError::out_of_range);
		return Solutions<T>{RealSet::simple, x};
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto quadratic(T a, T b, T c) -> std::expected<Solutions<T>, NumericError>
	{
		if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c))
			return std::unexpected(NumericError::non_finite);
		if (!fp::supported())
			return std::unexpected(NumericError::unavailable);
		if (a == 0)
			return linear(b, c);
		const int e = std::ilogb(std::max({std::abs(a), std::abs(b), std::abs(c)}));
		const double u = std::ldexp(double(a), -e), v = std::ldexp(double(b), -e), w = std::ldexp(double(c), -e);
		if (std::ldexp(u, e) != a || std::ldexp(v, e) != b || std::ldexp(w, e) != c)
			return std::unexpected(NumericError::out_of_range);
		namespace ex = numbers::expansion;
		const auto square = ex::two_product(v, v, ex::Product::fma),
				   cross = ex::two_product(-4 * u, w, ex::Product::fma);
		if (!square || !cross)
			return std::unexpected(NumericError::ill_conditioned);
		using E = ex::Expansion<double, 4>;
		auto d = E::Result{E{}};
		for (double part : {square->low, square->high, cross->low, cross->high})
		{
			d = d->add(part);
			if (!d)
				return std::unexpected(NumericError::ill_conditioned);
		}
		if (d->sign() < 0)
			return Solutions<T>{RealSet::empty};
		const auto representable = [](double x)
		{
			return std::isfinite(x) && std::abs(x) <= std::numeric_limits<T>::max() && (x == 0 || T(x) != 0);
		};
		if (d->sign() == 0)
		{
			const double x = -v / (2 * u);
			if (!representable(x) || (x == 0 && b != 0))
				return std::unexpected(NumericError::out_of_range);
			return Solutions<T>{RealSet::repeated, T(x)};
		}
		double delta{};
		for (auto term : d->terms())
			delta += term;
		const auto q = -.5 * (v + std::copysign(std::sqrt(delta), v));
		const double x = q / u, y = w / q;
		if (!representable(x) || !representable(y) || x == 0 || (y == 0 && c != 0))
			return std::unexpected(NumericError::out_of_range);
		if (T(x) == T(y))
			return std::unexpected(NumericError::ill_conditioned);
		return Solutions<T>{RealSet::pair, T(std::min(x, y)), T(std::max(x, y))};
	}
} // namespace almond::math::roots
