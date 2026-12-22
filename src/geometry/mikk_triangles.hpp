#pragma once

#include "almond/math/geometry/tangents.hpp"

namespace almond::math::geometry::tangents::detail
{
	// Private kernel for validated, nondegenerate triangles. False requests the reference path.
	auto triangle_frames(std::span<const Corner> input, std::span<Result> output, std::pmr::memory_resource& memory)
		-> bool;
} // namespace almond::math::geometry::tangents::detail
