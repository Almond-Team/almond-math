#pragma once

#include "almond/math/geometry/camera.hpp"
#include "almond/math/geometry/primitives.hpp"

namespace almond::math::geometry
{
	/// Builds a ray in camera coordinates from a projection made by the camera constructors.
	template <detail::SupportedCoefficient T, ClipConvention Convention, typename Camera>
	[[nodiscard]] auto screen_ray(const Projective<T, Convention, Camera>& projection,
	                              const linalg::Vec2<T, ScreenFrame<Convention, Camera>>& xy,
	                              Viewport<T> viewport) noexcept -> std::expected<Ray<T, Camera>, NumericError>
	{
		using Screen = ScreenFrame<Convention, Camera>;
		if (!detail::finite(xy))
		{
			return std::unexpected(NumericError::non_finite);
		}
		if (projection.matrix(3, 0) != T{} || projection.matrix(3, 1) != T{})
		{
			return std::unexpected(NumericError::invalid_argument);
		}
		const auto perspective_projection = projection.matrix(3, 2) != T{} && projection.matrix(3, 3) == T{};
		const auto orthographic_projection = projection.matrix(3, 2) == T{} && projection.matrix(3, 3) == T{1};
		if (!perspective_projection && !orthographic_projection)
		{
			return std::unexpected(NumericError::invalid_argument);
		}
		constexpr auto near_depth = Convention.order == DepthOrder::reverse ? T{1} : T{};
		const auto near_point = unproject(
			projection,
			ScreenPoint<T, Convention, Camera>{linalg::make_vec<T, Screen>(xy.at({0}), xy.at({1}), near_depth)},
			viewport);
		if (!near_point)
		{
			return std::unexpected(near_point.error());
		}
		const auto origin = perspective_projection ? Point<T, Camera>{} : *near_point;
		auto direction = near_point->coordinates();
		if (orthographic_projection)
		{
			// A constructed orthographic projection has parallel rays along the camera axis.
			constexpr auto sign = Convention.handedness == Handedness::right ? T{-1} : T{1};
			direction = linalg::make_vec<T, Camera>(T{}, T{}, sign);
		}
		const auto axis = UnitDirection<T, Camera>::make(Direction<T, Camera>{direction});
		if (!axis)
		{
			return std::unexpected(axis.error());
		}
		return Ray<T, Camera>::make(origin, *axis);
	}
} // namespace almond::math::geometry
