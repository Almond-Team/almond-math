#pragma once

namespace almond::math
{
	enum class NumericError
	{
		non_finite,
		invalid_argument,
		zero_length,
		degenerate,
		singular,
		shear,
		ill_conditioned,
		out_of_range,
		zero_weight,
		at_infinity,
		total_internal_reflection,
		zero_divisor,
	};
} // namespace almond::math
