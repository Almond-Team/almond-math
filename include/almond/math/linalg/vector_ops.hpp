#pragma once

#include <algorithm>
#include <cmath>
#include <expected>
#include <limits>
#include <span>

#include "almond/math/core/numeric_error.hpp"
#include "almond/math/linalg/vector.hpp"

namespace almond::math::detail
{
	template <typename Space, SupportedCoefficient T>
	[[nodiscard]] auto finite(const Element<Space, T>& value) noexcept -> bool
	{
		return std::ranges::all_of(std::span{value.coefficients().data(), Element<Space, T>::shape_type::size},
		                           [](T item)
		                           {
									   return std::isfinite(item);
								   });
	}
} // namespace almond::math::detail

namespace almond::math::linalg
{
	template <typename Space, detail::SupportedCoefficient T>
	requires detail::is_vector_space<Space>
	[[nodiscard]] auto try_normalize(const Element<Space, T>& value) noexcept
		-> std::expected<Element<Space, T>, NumericError>
	{
		if (!detail::finite(value))
		{
			return std::unexpected(NumericError::non_finite);
		}
		const auto input = std::span{value.coefficients().data(), space_traits<Space>::dimension};
		const auto maximum = std::abs(std::ranges::max(input, {},
		                                               [](T coefficient)
		                                               {
														   return std::abs(coefficient);
													   }));
		if (maximum == T{})
		{
			return std::unexpected(NumericError::zero_length);
		}
		Element<Space, T> scaled;
		std::ranges::transform(input, scaled.coefficients().data(),
		                       [maximum](T coefficient)
		                       {
								   return coefficient / maximum;
							   });
		return scale(scaled, T{1} / std::sqrt(dot(scaled, scaled)));
	}

	template <typename Space, detail::SupportedCoefficient T>
	requires detail::is_vector_space<Space>
	[[nodiscard]] auto length(const Element<Space, T>& value) noexcept -> T
	{
		auto norm = T{};
		for (const auto coefficient : std::span{value.coefficients().data(), space_traits<Space>::dimension})
		{
			norm = std::hypot(norm, coefficient);
		}
		return norm;
	}

	template <typename Space, detail::SupportedCoefficient T>
	requires detail::is_vector_space<Space>
	[[nodiscard]] auto distance(const Element<Space, T>& first, const Element<Space, T>& second) noexcept -> T
	{
		return length(first - second);
	}

	/// Interpolates component by component. Factors outside [0, 1] extrapolate.
	template <typename Space, detail::SupportedCoefficient T>
	requires detail::is_vector_space<Space>
	[[nodiscard]] constexpr auto mix(const Element<Space, T>& first, const Element<Space, T>& second,
	                                 std::same_as<T> auto factor) noexcept -> Element<Space, T>
	{
		constexpr auto dimension = space_traits<Space>::dimension;
		Element<Space, T> result;
		std::ranges::transform(std::span{first.coefficients().data(), dimension},
		                       std::span{second.coefficients().data(), dimension}, result.coefficients().data(),
		                       [factor](T lhs, T rhs)
		                       {
								   return std::lerp(lhs, rhs, factor);
							   });
		return result;
	}

	/// Each coefficient is clamped to the same interval. lower must be no greater than upper.
	template <typename Space, detail::SupportedCoefficient T>
	requires detail::is_vector_space<Space>
	[[nodiscard]] constexpr auto clamp(const Element<Space, T>& value, std::same_as<T> auto lower,
	                                   std::same_as<T> auto upper) noexcept -> Element<Space, T>
	{
		Element<Space, T> result;
		std::ranges::transform(std::span{value.coefficients().data(), space_traits<Space>::dimension},
		                       result.coefficients().data(),
		                       [lower, upper](T coefficient) -> T
		                       {
								   return std::clamp(coefficient, lower, upper);
							   });
		return result;
	}

	/// Reflects an incident vector about a unit normal.
	template <typename Space, detail::SupportedCoefficient T>
	requires detail::is_vector_space<Space>
	[[nodiscard]] constexpr auto reflect(const Element<Space, T>& incident, const Element<Space, T>& normal) noexcept
		-> Element<Space, T>
	{
		return incident - scale(normal, T{2} * dot(incident, normal));
	}

	/// eta is the incident index divided by the transmitted index. The normal faces the incident medium.
	template <typename Space, detail::SupportedCoefficient T>
	requires detail::is_vector_space<Space>
	[[nodiscard]] auto try_refract(const Element<Space, T>& incident, const Element<Space, T>& normal,
	                               std::same_as<T> auto eta) noexcept -> std::expected<Element<Space, T>, NumericError>
	{
		if (!detail::finite(incident) || !detail::finite(normal) || !std::isfinite(eta))
		{
			return std::unexpected(NumericError::non_finite);
		}
		constexpr T unit_tolerance = T{8} * std::numeric_limits<T>::epsilon();
		const auto cosine = std::clamp(dot(incident, normal), T{-1}, T{1});
		if (eta <= T{} || cosine > T{} || std::abs(dot(normal, normal) - T{1}) > unit_tolerance ||
		    std::abs(dot(incident, incident) - T{1}) > unit_tolerance)
		{
			return std::unexpected(NumericError::invalid_argument);
		}
		const auto tangent = incident - scale(normal, cosine);
		const auto transmitted_sine = eta * length(tangent);
		if (transmitted_sine > T{1})
		{
			return std::unexpected(NumericError::total_internal_reflection);
		}
		return scale(tangent, eta) - scale(normal, std::sqrt(T{1} - (transmitted_sine * transmitted_sine)));
	}
} // namespace almond::math::linalg
