#include "almond/math/core/arithmetic.hpp"
#include "almond/math/sum.hpp"

double almond::math::sum(std::span<const double> values) noexcept
{
	double total = 0.0;
	for (const double value : values)
	{
		total = add(total, value);
	}
	return total;
}
