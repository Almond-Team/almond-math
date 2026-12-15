#pragma once

#include "almond/math/core/element.hpp"

namespace almond::math
{
	template <detail::SupportedCoefficient T = float, typename Tag = void>
	using Scalar = Element<ScalarSpace<Tag>, T>;

	template <detail::SupportedCoefficient T, typename ShapeType, typename Tag = void>
	using Tensor = Element<TensorSpace<ShapeType, Tag>, T>;
} // namespace almond::math
