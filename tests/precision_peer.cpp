#include "almond/math/linalg/vector.hpp"
#include "almond/math/numeric.hpp"
#include "precision_peer.hpp"

namespace almond::math::tests
{
	auto precision_peer(linalg::Vec3<float> value) -> PrecisionReceipt
	{
		static_assert(std::same_as<accumulator_t<float>, decltype(linalg::dot(value, value))>);
		return {value, sizeof(value), alignof(decltype(value)), numeric::sum_as<accumulator_t<float>>(value),
		        numeric::rsqrt(value[0])};
	}
} // namespace almond::math::tests
