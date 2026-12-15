#pragma once

#include <cstddef>
#include <expected>

#include "almond/math/ga/pga3/primitives.hpp"

namespace almond::math::ga::pga3
{
	namespace projective_detail
	{
		template <bool Inverse, typename Frame, almond::math::detail::SupportedCoefficient T, std::size_t... Blades>
		[[nodiscard]] constexpr auto complement(const SparseMV<Pga3<Frame>, T, Blades...>& value) noexcept
		{
			using Algebra = Pga3<Frame>;
			constexpr auto pseudoscalar = algebra_traits<Algebra>::blade_count - 1;
			constexpr auto support = detail::support_if<Algebra>(
				[](std::size_t mask)
				{
					return ((mask == (pseudoscalar ^ Blades)) || ...);
				});
			using Result = typename detail::ResultFor<Algebra, T, support>::type;
			Result result;
			for (std::size_t index = 0; index < Result::support.size(); ++index)
			{
				const auto output = Result::support.at(index);
				const auto input = pseudoscalar ^ output;
				const auto term = Inverse ? detail::blade_product<Algebra>(output, input) :
				                            detail::blade_product<Algebra>(input, output);
				result.coefficients().at(index) = static_cast<T>(term.weight) * value.coefficient(input);
			}
			return result;
		}
	} // namespace projective_detail

	/// Maps each basis blade A to its right complement C with A ^ C = e0123.
	template <typename Frame, almond::math::detail::SupportedCoefficient T, std::size_t... Blades>
	[[nodiscard]] constexpr auto right_complement(const SparseMV<Pga3<Frame>, T, Blades...>& value) noexcept
	{
		return projective_detail::complement<false>(value);
	}

	template <typename Frame, almond::math::detail::SupportedCoefficient T, std::size_t... Blades>
	[[nodiscard]] constexpr auto inverse_right_complement(const SparseMV<Pga3<Frame>, T, Blades...>& value) noexcept
	{
		return projective_detail::complement<true>(value);
	}

	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto join(const Point<T, Frame>& first, const Point<T, Frame>& second) noexcept
		-> std::expected<Line<T, Frame>, NumericError>
	{
		const auto exterior = wedge(right_complement(first.coefficients()), right_complement(second.coefficients()));
		return Line<T, Frame>::from_coefficients(inverse_right_complement(exterior));
	}

	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto join(const Point<T, Frame>& point, const Line<T, Frame>& line) noexcept
		-> std::expected<Plane<T, Frame>, NumericError>
	{
		const auto exterior = wedge(right_complement(point.coefficients()), right_complement(line.coefficients()));
		return Plane<T, Frame>::from_coefficients(inverse_right_complement(exterior));
	}

	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto meet(const Plane<T, Frame>& first, const Plane<T, Frame>& second) noexcept
		-> std::expected<Line<T, Frame>, NumericError>
	{
		return Line<T, Frame>::from_coefficients(wedge(first.coefficients(), second.coefficients()));
	}

	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto meet(const Line<T, Frame>& line, const Plane<T, Frame>& plane) noexcept
		-> std::expected<Point<T, Frame>, NumericError>
	{
		return Point<T, Frame>::from_coefficients(wedge(line.coefficients(), plane.coefficients()));
	}
} // namespace almond::math::ga::pga3
