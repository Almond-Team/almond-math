#include "almond/math/core/arithmetic.hpp"
#include "almond/math/ffi.h"

double almond_math_add(double lhs, double rhs)
{
	return almond::math::add(lhs, rhs);
}
