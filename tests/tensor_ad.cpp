#include "almond/math/calculus/tensor.hpp"
#include "almond/math/graph.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using X = VectorSpace<2>;
		using Y = VectorSpace<3>;
		template <typename T, typename... P>
		auto pairing() -> bool
		{
			using A = tensor::Value<T, X, dual_t<Y>>;
			using B = tensor::Value<T, Y, X>;
			A a, da;
			B b, db;
			for (size_t i = 0; i < 6; ++i)
			{
				a.at({i % 2, i / 2}) = T(i + 1);
				da.at({i % 2, i / 2}) = T(i) - 2;
				b.at({i / 2, i % 2}) = T(i + 3);
				db.at({i / 2, i % 2}) = T(i % 3);
			}
			using C = decltype(tensor::contract<P...>(a, b));
			calculus::TensorCovector<typename C::space_type, T> seed;
			size_t k = 0;
			detail::visit_indices(C::shape_type::extents,
			                      [&](auto i)
			                      {
									  seed.coefficients.at(i) = T(++k);
									  return true;
								  });
			graph::Recorder g;
			auto x = g.input<A>("left");
			auto y = g.input<B>("right");
			auto forward = g.apply<C>(
				"jvp",
				[=](const A& u, const B& v)
				{
					return calculus::contract_jvp<P...>(u, v, da, db);
				},
				x, y);
			auto reverse = [=](const A& u, const B& v)
			{
				return calculus::contract_vjp<P...>(u, v, seed);
			};
			auto back = g.apply<decltype(reverse(a, b))>("vjp", reverse, x, y);
			graph::Execution run{g.finish().value()};
			if (!run.set(x, a) || !run.set(y, b))
				return false;
			auto d = run.evaluate(forward);
			auto r = run.evaluate(back);
			auto pair = [](const auto& a, const auto& b)
			{
				T sum{};
				detail::visit_indices(std::remove_cvref_t<decltype(a)>::shape_type::extents,
				                      [&](auto i)
				                      {
										  sum += a.at(i) * b.at(i);
										  return true;
									  });
				return sum;
			};
			return d && r &&
			       pair(*d, seed.coefficients) == pair(da, r->first.coefficients) + pair(db, r->second.coefficients) &&
			       pair(*d, seed.coefficients) == pair(tensor::contract<P...>(da, b), seed.coefficients) +
			                                          pair(tensor::contract<P...>(a, db), seed.coefficients);
		}
		template <typename T>
		auto transpose_ad() -> bool
		{
			tensor::Value<T, X, Y> a;
			std::array<T, 12> buf{};
			auto v = *tensor::View<T, X, Y>::make(std::span{buf}, {6, 2});
			for (size_t i = 0; i < 6; ++i)
				a.at({i % 2, i / 2}) = v.at({i % 2, i / 2}) = T(i + 1);
			for (auto src : {tensor::view(a), v})
			{
				auto [y, j] = calculus::linearize_permutation<1, 0>(src);
				static_assert(std::same_as<typename decltype(j)::shape_type, Shape<3, 2, 2, 3>>);
				auto out = calculus::apply(j, a);
				auto back = calculus::pullback(j, calculus::TensorCovector<typename decltype(y)::space_type, T>{y});
				for (size_t i = 0; i < 6; ++i)
					if (y.at({i / 2, i % 2}) != T(i + 1) || out.at({i / 2, i % 2}) != T(i + 1) ||
					    back.coefficients.at({i % 2, i / 2}) != T(i + 1))
						return false;
			}
			return pairing<T>() && pairing<T, tensor::Axes<1, 0>>();
		}
	} // namespace
	auto tensor_ad() -> bool
	{
		return transpose_ad<float>() && transpose_ad<double>();
	}
} // namespace almond::math::tests
