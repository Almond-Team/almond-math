#pragma once

#include <expected>

#include "almond/math/ga/cga3.hpp"
#include "almond/math/ga/pga3.hpp"

namespace almond::math::ga
{
	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto to_pga(geometry::Point<T, Frame> point) noexcept
		-> std::expected<pga3::Point<T, Frame>, NumericError>
	{
		return pga3::Point<T, Frame>::make(point.coordinates());
	}

	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto to_pga(const cga3::Point<T, Frame>& point) noexcept
		-> std::expected<pga3::Point<T, Frame>, NumericError>
	{
		return to_pga(point.cartesian());
	}

	/// Preserves a finite point and its frame. An ideal PGA point has no direction-preserving CGA counterpart.
	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto to_cga(const pga3::Point<T, Frame>& point) noexcept
		-> std::expected<cga3::Point<T, Frame>, NumericError>
	{
		return point.cartesian().and_then(
			[](auto cartesian)
			{
				return cga3::Point<T, Frame>::make(cartesian);
			});
	}

	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto to_pga(const geometry::Plane<T, Frame>& plane) noexcept
		-> std::expected<pga3::Plane<T, Frame>, NumericError>
	{
		return pga3::Plane<T, Frame>::make(plane.normal(), plane.offset());
	}

	template <almond::math::detail::SupportedCoefficient T, typename Frame>
	[[nodiscard]] auto to_cartesian(const pga3::Plane<T, Frame>& plane) noexcept
		-> std::expected<geometry::Plane<T, Frame>, NumericError>
	{
		return geometry::Plane<T, Frame>::make(plane.normal(), plane.offset())
		    .or_else(
				[](NumericError error) -> std::expected<geometry::Plane<T, Frame>, NumericError>
				{
					return std::unexpected(error == NumericError::degenerate ? NumericError::at_infinity : error);
				});
	}

	template <almond::math::detail::SupportedCoefficient T, typename From, typename To>
	[[nodiscard]] auto to_cga(const pga3::Motor<T, From, To>& motor) noexcept
		-> std::expected<cga3::ConformalMap<T, From, To>, NumericError>
	{
		return cga3::ConformalMap<T, From, To>::from_rigid(motor.to_rigid());
	}
} // namespace almond::math::ga
