#include "almond/math/linalg/vector.hpp"
#include "almond/math/tensor/symbols.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace tensor;
		using V = VectorSpace<2>;
		using W = VectorSpace<2, struct Other>;
		template <class X>
		concept Applies = requires(X x) { linalg::apply(as_map<V, V>(kronecker_delta<V, double>()), x); };
		static_assert(!Applies<Element<W, double>>);
		static_assert(kronecker_delta<2>(1, 1) == 1 && kronecker_delta<2>(1, 0) == 0 && !kronecker_delta<2>(2, 0));
		static_assert(levi_civita<2>({1, 0}) == -1 && levi_civita<4>({3, 2, 1, 0}) == 1);
		static_assert(levi_civita<3>({2, 0, 1}) == 1 && levi_civita<3>({1, 0, 2}) == -1 &&
		              levi_civita<3>({2, 2, 0}) == 0 && !levi_civita<3>({1, 1, 3}));
	} // namespace
	bool index_symbols()
	{
		constexpr auto id = as_map<V, V>(kronecker_delta<V, double>());
		static_assert(id(0, 0) + id(1, 1) == 2);
		auto g = id;
		g(0, 1) = g(1, 0) = 1;
		g(1, 1) = 2;
		auto v = linalg::apply(id, linalg::make_vec(2., 3.));
		auto a = linalg::apply(g, v);
		if (v[0] != 2 || v[1] != 3 || a[0] != 5 || a[1] != 8)
			return false;
		for (std::size_t j = 0; j < 3; ++j)
			for (std::size_t k = 0; k < 3; ++k)
				for (std::size_t l = 0; l < 3; ++l)
					for (std::size_t m = 0; m < 3; ++m)
					{
						int s = 0;
						for (std::size_t i = 0; i < 3; ++i)
							s += *levi_civita<3>({i, j, k}) * *levi_civita<3>({i, l, m});
						if (s != *kronecker_delta<3>(j, l) * *kronecker_delta<3>(k, m) -
						             *kronecker_delta<3>(j, m) * *kronecker_delta<3>(k, l))
							return false;
					}
		return true;
	}
} // namespace almond::math::tests
