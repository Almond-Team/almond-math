#pragma once

#include <cmath>
#include <expected>

#include "almond/math/calculus/jet.hpp"
#include "almond/math/core/numeric_error.hpp"
#include "almond/math/linalg/vector_ops.hpp"
#include "almond/math/numeric.hpp"

namespace almond::math::numbers
{
	template <FirstOrder J>
	[[nodiscard]] auto lift_unary(const J& x, typename jet_traits<J>::scalar value,
	                              typename jet_traits<J>::scalar slope) noexcept -> J
	{
		J result{value};
		for (std::size_t i = 0; i < jet_traits<J>::width; ++i)
			tangent(result, i) = tangent(x, i) * slope;
		return result;
	}
	template <FirstOrder J>
	[[nodiscard]] auto sin(const J& x) noexcept -> J
	{
		using std::cos;
		using std::sin;
		return lift_unary(x, sin(x.real), cos(x.real));
	}
	template <FirstOrder J>
	[[nodiscard]] auto cos(const J& x) noexcept -> J
	{
		using std::cos;
		using std::sin;
		return lift_unary(x, cos(x.real), -sin(x.real));
	}
	template <FirstOrder J>
	[[nodiscard]] auto exp(const J& x) noexcept -> J
	{
		using std::exp;
		auto y = exp(x.real);
		return lift_unary(x, y, y);
	}
	template <FirstOrder J>
	[[nodiscard]] auto log(const J& x) noexcept -> J
	{
		using std::log;
		using T = typename jet_traits<J>::scalar;
		return lift_unary(x, log(x.real), coefficient_traits<T>::one() / x.real);
	}
	template <FirstOrder J>
	[[nodiscard]] auto sqrt(const J& x) noexcept -> J
	{
		using std::sqrt;
		using T = typename jet_traits<J>::scalar;
		auto y = sqrt(x.real);
		return lift_unary(x, y, coefficient_traits<T>::one() / (y + y));
	}
} // namespace almond::math::numbers

namespace almond::math::calculus
{
	/// The unit direction is shared by every directional derivative.
	template <typename Space, numbers::FirstOrder J>
	requires detail::is_vector_space<Space> && detail::SupportedCoefficient<typename numbers::jet_traits<J>::scalar>
	[[nodiscard]] auto try_normalize(const Element<Space, J>& v) -> std::expected<Element<Space, J>, NumericError>
	{
		using T = typename numbers::jet_traits<J>::scalar;
		using V = Element<Space, T>;
		V base;
		constexpr auto n = space_traits<Space>::dimension;
		for (std::size_t i = 0; i < n; ++i)
			base.at({i}) = v.at({i}).real;
		auto unit = linalg::try_normalize(base);
		if (!unit)
			return std::unexpected(unit.error());
		const auto len = linalg::length(base);
		Element<Space, J> result;
		for (std::size_t i = 0; i < n; ++i)
			result.at({i}).real = unit->at({i});
		for (std::size_t lane = 0; lane < numbers::jet_traits<J>::width; ++lane)
		{
			V seed;
			for (std::size_t i = 0; i < n; ++i)
				seed.at({i}) = tangent(v.at({i}), lane);
			const auto d = (seed - *unit * linalg::dot(*unit, seed)) / len;
			if (!detail::finite(d))
				return std::unexpected(NumericError::out_of_range);
			for (std::size_t i = 0; i < n; ++i)
				tangent(result.at({i}), lane) = d.at({i});
		}
		return result;
	}
} // namespace almond::math::calculus
