#pragma once
#include <cstddef>

#include "almond/math/linalg/vector.hpp"

namespace almond::math::tests
{
	struct PrecisionReceipt
	{
		linalg::Vec3<float> data;
		std::size_t size, alignment;
		accumulator_t<float> sum;
		compute_t<float> inverse;
	};
	auto precision_peer(linalg::Vec3<compute_t<float>> value) -> PrecisionReceipt;
} // namespace almond::math::tests
