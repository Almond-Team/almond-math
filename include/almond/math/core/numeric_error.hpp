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
		no_convergence,
		unavailable,
		imaginary,
		branch_cut,
		wrong_component,
	};
} // namespace almond::math
