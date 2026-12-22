#pragma once

#include "almond/math/geometry/primitives.hpp"

namespace almond::math::fractals
{
	template <typename T, typename Frame, std::size_t N>
	[[nodiscard]] auto trap_distance(geometry::Point<T, Frame, N> x, geometry::Point<T, Frame, N> center) -> T
	{
		return linalg::distance(x.coordinates(), center.coordinates());
	}

	/// Circle in two dimensions, sphere in three.
	template <typename T, typename Frame, std::size_t N>
	[[nodiscard]] auto trap_distance(geometry::Point<T, Frame, N> x, geometry::Point<T, Frame, N> center, T radius) -> T
	{
		if (!(radius >= T{}))
			return std::numeric_limits<T>::quiet_NaN();
		return std::abs(trap_distance(x, center) - radius);
	}
	template <typename T, typename Frame>
	[[nodiscard]] auto trap_distance(geometry::Point<T, Frame> x, const geometry::Line<T, Frame>& line) -> T
	{
		const auto delta = (x - line.origin()).coordinates();
		const auto axis = line.axis().direction().coordinates();
		return linalg::length(delta - scale(axis, linalg::dot(delta, axis)));
	}
	template <typename T, typename Frame>
	[[nodiscard]] auto trap_distance(geometry::Point<T, Frame> x, const geometry::Plane<T, Frame>& plane) -> T
	{
		return std::abs(plane.evaluate(x)) / linalg::length(plane.normal().coordinates());
	}
} // namespace almond::math::fractals
