#define SNITCH_IMPLEMENTATION
#include <snitch/snitch_all.hpp>

#include "almond/math/core/arithmetic.hpp"

TEST_CASE("add can be evaluated at compile time")
{
	CONSTEXPR_CHECK(almond::math::add(2.0, 5.0) == 7.0);
}
