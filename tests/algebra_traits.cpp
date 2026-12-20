#include "almond/math/core/algebra_traits.hpp"
#include "almond/math/ga/models.hpp"

namespace
{
	struct OtherAlgebra {};
} // namespace

template <>
struct almond::math::algebra_traits<OtherAlgebra>
{
	using base_space = VectorSpace<3>;
	using metric_type = ga::DiagonalMetric<1, 1, 1>;
};

static_assert(!almond::math::ga::detail::CliffordAlgebra<OtherAlgebra>);
static_assert(almond::math::ga::detail::CliffordAlgebra<almond::math::ga::Ega3<>>);
static_assert(almond::math::ga::detail::CliffordAlgebra<almond::math::ga::Pga3<>>);
static_assert(almond::math::ga::detail::CliffordAlgebra<almond::math::ga::Cga3<>>);
