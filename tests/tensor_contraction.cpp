#include <array>

#include "almond/math/linalg/quaternion.hpp"
#include "almond/math/tensor/contraction.hpp"

namespace
{
	using namespace almond::math;
	using namespace almond::math::tensor;
	struct World;
	struct Camera;
	using X = VectorSpace<2>;
	using Y = VectorSpace<3, World>;
	using Z = VectorSpace<4>;
	using A = Value<float, X, Y>;
	using B = Value<float, dual_t<Y>, dual_t<X>>;
	template <typename L, typename R, typename... P>
	concept CanContract = requires(L a, R b) { contract<P...>(a, b); };
	static_assert(CanContract<A, B, Axes<0, 1>, Axes<1, 0>>);
	static_assert(!CanContract<A, B, Axes<0, 1>, Axes<0, 1>>);
	static_assert(!CanContract<A, B, Axes<2, 1>>);
	static_assert(!CanContract<A, A, Axes<0, 0>>);
	static_assert(!CanContract<A, Value<float, dual_t<VectorSpace<3, Camera>>>, Axes<1, 0>>);

	constexpr auto rectangular(Index<3> strides) -> bool
	{
		std::array<float, 36> data{};
		data.fill(-1);
		auto t = *View<float, X, Y, Z>::make(std::span{data}, strides);
		for (std::size_t i = 0; i < 2; ++i)
			for (std::size_t j = 0; j < 3; ++j)
				for (std::size_t k = 0; k < 4; ++k)
					t.at({i, j, k}) = static_cast<float>(100 * i + 10 * j + k);
		Value<float, dual_t<Y>> v;
		v[0] = 1;
		v[1] = -2;
		v[2] = 4;
		const auto result = contract<Axes<1, 0>>(t, v);
		static_assert(std::same_as<decltype(result), const Value<float, X, Z>>);
		auto alias = *t.fix<1>(0);
		const auto before = data;
		if (contract_into<Axes<1, 0>>(alias, t, v) || before != data)
			return false;
		Value<float, X, Z> separate;
		if (!contract_into<Axes<1, 0>>(view(separate), t, v))
			return false;
		for (std::size_t i = 0; i < 2; ++i)
			for (std::size_t k = 0; k < 4; ++k)
			{
				float expected = 0;
				for (std::size_t j = 0; j < 3; ++j)
					expected += t.at({i, j, k}) * v[j];
				if (result(i, k) != expected || separate(i, k) != expected)
					return false;
			}
		return result(1, 3) == 369 && data.back() == -1 && t.swap_axes<0, 2>().at({3, 2, 1}) == 123;
	}
	static_assert(rectangular({16, 5, 1}) && rectangular({1, 3, 9}));
	constexpr auto double_pairing() -> bool
	{
		A a;
		B b;
		float expected = 0;
		for (std::size_t i = 0; i < 2; ++i)
			for (std::size_t j = 0; j < 3; ++j)
			{
				a(i, j) = static_cast<float>(i * 4 + j);
				b(j, i) = static_cast<float>(j + 2 * i);
				expected += a(i, j) * b(j, i);
			}
		auto partial = contract<Axes<1, 0>>(a, b);
		auto complete = contract<Axes<0, 1>, Axes<1, 0>>(a, b);
		return complete.at({}) == expected && trace(partial).at({}) == expected &&
		       contract<>(a, b).at({1, 2, 2, 1}) == a(1, 2) * b(2, 1);
	}
	static_assert(double_pairing());

	constexpr auto ordered() -> bool
	{
		using Q = linalg::Quat<float>;
		Value<Q, X> x;
		Value<Q, dual_t<X>> y;
		x[0] = Q{0, 1, 0, 0};
		y[0] = Q{0, 0, 1, 0};
		const auto ij = contract<Axes<0, 0>>(x, y).at({});
		const auto ji = contract<Axes<0, 0>>(y, x).at({});
		return ij.imaginary()[2] == 1 && ji.imaginary()[2] == -1;
	}
	static_assert(ordered());
} // namespace
