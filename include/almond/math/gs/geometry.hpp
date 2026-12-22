#pragma once

#include "almond/math/geometry/roles.hpp"
#include "almond/math/linalg/covariance.hpp"

namespace almond::math::gs
{
	enum class ViewSign
	{
		camera_to_anchor,
		anchor_to_camera
	};
	/// The columns are scaled axes. An affine map can make them non-orthogonal.
	template <typename T = float, typename Frame = void>
	struct Geometry
	{
		using Space = VectorSpace<3, Frame>;
		using Factor = linalg::LinearMap<Space, Space, T>;
		geometry::Point<T, Frame> center{};
		Factor factor = linalg::identity<Space, T>();
	};
} // namespace almond::math::gs
