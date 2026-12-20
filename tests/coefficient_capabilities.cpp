#include <cstdint>

#include "almond/math/core/coefficient_traits.hpp"
#include "almond/math/linalg/linear_map.hpp"
#include "almond/math/linalg/vector.hpp"
#include "almond/math/tensor.hpp"

namespace
{
	// Upper triangular two by two matrices.
	struct Triangular
	{
		int a{}, b{}, d{};
		friend constexpr auto operator+(Triangular x, Triangular y) noexcept -> Triangular
		{
			return {x.a + y.a, x.b + y.b, x.d + y.d};
		}
		friend constexpr auto operator*(Triangular x, Triangular y) noexcept -> Triangular
		{
			return {x.a * y.a, x.a * y.b + x.b * y.d, x.d * y.d};
		}
	};
} // namespace

template <>
struct almond::math::coefficient_traits<Triangular>
{
	using storage_type = Triangular;
	static constexpr auto zero() noexcept -> Triangular
	{
		return {};
	}
};

namespace
{
	using namespace almond::math;
	static_assert(LinearCoefficient<float> && UnitCoefficient<double> && InvolutiveCoefficient<float>);
	static_assert(OrderedCoefficient<double> && DivisibleCoefficient<float>);
	static_assert(detail::StorageCoefficient<std::int32_t> && detail::StorageCoefficient<std::uint32_t>);
	static_assert(!LinearCoefficient<std::int32_t> && !DivisibleCoefficient<std::uint32_t>);
	static_assert(LinearCoefficient<Triangular> && !UnitCoefficient<Triangular>);
	static_assert(!OrderedCoefficient<Triangular> && !InvolutiveCoefficient<Triangular>);
	static_assert(!SubtractableCoefficient<Triangular> && !DivisibleCoefficient<Triangular>);
} // namespace
namespace
{
	struct Local;
	struct World;
	template <typename A, typename B>
	concept Summable = requires(A a, B b) { a + b; };
	template <typename A>
	concept HasDot = requires(A a) { linalg::dot(a, a); };
	using V = linalg::Vec<Triangular, 1, Local>;
	using Space = V::space_type;
	static_assert(!Summable<V, linalg::Vec<Triangular, 1, World>>);
	static_assert(!Summable<V, linalg::Vec<float, 1, Local>>);
	static_assert(!HasDot<V>);
	static_assert(std::same_as<decltype(Tensor<Triangular, Shape<2, 3>>{} + Tensor<Triangular, Shape<2, 3>>{}),
	                           Tensor<Triangular, Shape<2, 3>>>);
	constexpr auto ordered_actions() -> bool
	{
		constexpr Triangular x{2, 0, 1}, y{0, 3, 0};
		auto v = linalg::make_vec<Triangular, Local>(y);
		linalg::LinearMap<Space, Space, Triangular> a, b;
		a(0, 0) = x;
		b(0, 0) = y;
		return (x * v)[0].b == 6 && (v * x)[0].b == 3 && scale(v, x)[0].b == 3 && linalg::apply(a, v)[0].b == 6 &&
		       linalg::compose(a, b)(0, 0).b == 6 && linalg::compose(b, a)(0, 0).b == 3;
	}
	static_assert(ordered_actions());
} // namespace
