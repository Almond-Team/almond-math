#pragma once

#include "almond/math/core/element.hpp"

namespace almond::math
{
	template <detail::ValueCoefficient T = float, typename Tag = void>
	using Scalar = Element<ScalarSpace<Tag>, T>;

	template <detail::ValueCoefficient T, typename ShapeType, typename Tag = void>
	using Tensor = Element<TensorSpace<ShapeType, Tag>, T>;
} // namespace almond::math
