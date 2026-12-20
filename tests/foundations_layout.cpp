#include <cstddef>
#include <limits>

#include "almond/math/core/coordinates.hpp"
#include "almond/math/ga/models.hpp"
#include "almond/math/linalg.hpp"
#include "almond/math/spaces/dual.hpp"
#include "almond/math/tensor.hpp"

namespace
{
	using namespace almond::math;

	struct World;
	using V = VectorSpace<3, World>;
	static_assert(CoordinateSpace<V> && CoordinateSpace<ScalarSpace<>> && CoordinateSpace<TensorSpace<Shape<2, 3>>>);
	static_assert(!CoordinateSpace<World> && !CoordinateSpace<ga::Pga3<>>);
	static_assert(std::same_as<dual_t<V>, linalg::DualSpace<V>>);
	static_assert(std::same_as<dual_t<dual_t<V>>, V>);
	static_assert(std::same_as<linalg::Covector<V, float>, Element<dual_t<V>, float>>);

	template <typename T, std::size_t Count>
	constexpr bool packed_floats = sizeof(T) == Count * sizeof(float) && alignof(T) == alignof(float);

	static_assert(packed_floats<linalg::Vec3<float>, 3>);
	static_assert(packed_floats<linalg::Mat<2, 3, float>, 6>);
	static_assert(packed_floats<linalg::Quat<float>, 4>);
	static_assert(packed_floats<Tensor<float, Shape<2, 3, 4>>, 24>);
	static_assert(packed_floats<ga::DenseMV<ga::Ega3<>>, 8>);
	static_assert(packed_floats<ga::DenseMV<ga::Pga3<>>, 16>);
	static_assert(packed_floats<ga::DenseMV<ga::Cga3<>>, 32>);

	constexpr auto check_action() -> bool
	{
		linalg::Mat<2, 3, float> map{};
		map(1, 2) = 3;
		linalg::Vec3<float> x{};
		x[2] = 4;
		return linalg::apply(map, x)[1] == 12;
	}

	static_assert(check_action());

	using S = Shape<2, 3, 4>;
	static_assert(logical_ordinal<S>({1, 0, 0}) == 12 && logical_index<S>(12) == Index<3>{1, 0, 0});
	static_assert(checked_offset<S>({1, 0, 0}, packed_strides<S>(), 24) == 1);
	static_assert(checked_offset<S>({1, 2, 3}, {1, 3, 9}, 36) == 34);
	static_assert(!logical_index<S>(24) && !logical_ordinal<S>({0, 3, 0}));
	static_assert(logical_index<Shape<>>(0) == Index<0>{} && logical_ordinal<Shape<>>({}) == 0);
	static_assert(checked_offset<Shape<>>({}, {}, 1) == 0 && !checked_offset<Shape<>>({}, {}, 0));
	constexpr auto maximum = std::numeric_limits<std::size_t>::max();
	static_assert(!checked_offset<S>({1, 1, 1}, {1, maximum, 2}, maximum));
	static_assert(!detail::size_sum(maximum, 1) && checked_power(3, 4) == 81);
	static_assert(!checked_power(2, std::numeric_limits<std::size_t>::digits));
	static_assert(checked_binomial(maximum, maximum - 1) == maximum && !checked_binomial(maximum, 2));
	static_assert(checked_binomial(4, 2) == 6 && checked_binomial(4, 5) == 0 && checked_binomial(4, 0) == 1);
} // namespace
