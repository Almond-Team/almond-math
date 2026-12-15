#pragma once

namespace almond::math
{
	enum class ViewError
	{
		invalid_stride,
		outside_buffer,
		overlapping_elements,
		mismatched_extents,
		invalid_index,
	};
} // namespace almond::math
