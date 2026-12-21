#include "almond/math/numbers/interval_arithmetic.hpp"

auto main() -> int
{
	using namespace almond::math::interval;
	const auto x = *Interval<double>::point(2.);
	const auto result = multiply(x, x);
	return supported() || result || result.error() != almond::math::NumericError::unavailable;
}
