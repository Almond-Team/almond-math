#include "almond/math/calculus/connection.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool levi_civita_connection()
	{
		using namespace calculus;
		auto c = coordinates::polar<>();
		using C = decltype(c);
		using V = C::Local;
		auto op = on_chart(c);
		auto p = *C::Arguments::make({2}, {1});
		auto x = p.components();
		auto v = local::direction<double, V>(1);
		auto g = christoffel(op, x);
		auto h = op.evaluate(covariant_hessian(op,
		                                       [](auto& y)
		                                       {
												   return y[0] * y[0];
											   }),
		                     p)
		             .value();
		auto eq = [](double a, double b)
		{
			return std::abs(a - b) < 1e-10;
		};
		if (!eq(g[0](1, 1), .5) || !eq(g[1](1, 0), .5) || !eq(g[1](0, 1), -2.) || !eq(h(0, 0), 2.) || !eq(h(1, 1), 8.))
			return false;
		auto metric = [&]<class B>(const Element<V, B>& y)
		{
			auto m = op.gram(y);
			tensor::Value<B, dual_t<V>, dual_t<V>> a;
			a.coefficients() = m.coefficients();
			return a;
		};
		for (auto u : {v, local::direction<double, V>(0)})
		{
			auto dm = covariant(op, metric, x, u);
			for (std::size_t i = 0; i < 4; ++i)
				if (!eq(dm.coefficients().data()[i], 0))
					return false;
		}
		auto vector = [](const auto& y)
		{
			return y;
		};
		auto form = op.flat(vector);
		auto pair = [](auto a, auto b)
		{
			return a[0] * b[0] + a[1] * b[1];
		};
		auto lhs = covariant(
			op,
			[&](auto& y)
			{
				return pair(form(y), y);
			},
			x, v);
		return eq(lhs, pair(covariant(op, form, x, v), x) + pair(form(x), covariant(op, vector, x, v)));
	}
} // namespace almond::math::tests
