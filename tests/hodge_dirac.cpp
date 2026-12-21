#include "almond/math/calculus/forms.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace coordinates;
		using namespace exterior;
		using namespace calculus;
		bool greens()
		{
			using V = VectorSpace<2>;
			auto n = linalg::make_vec(1., 0.);
			Form<V, 1, double> a;
			Form<V, 2, double> b;
			a[0] = 1;
			b[0] = 2;
			if (green_trace<V, double, 1>(n, a, b, TraceCondition::relative) != 0 ||
			    green_trace<V, double, 1>(n, a, b, TraceCondition::absolute))
				return false;
			a[1] = 2;
			b[0] = 0;
			return green_trace<V, double, 1>(n, a, b, TraceCondition::absolute) == 0;
		}
		bool adjoint()
		{
			auto op = on_chart(cartesian<1>());
			auto a = [](const auto& y)
			{
				return y[0];
			};
			auto b = []<class V, class T>(const Element<V, T>& y)
			{
				Form<V, 1, T> w;
				w[0] = y[0] - y[0] * y[0];
				return w;
			};
			double lhs = 0, rhs = 0;
			for (double x : {0., 0.5, 1.})
			{
				auto p = *Coordinates<Cartesian<1>>::make({x});
				auto scale = x == 0.5 ? 4. : 1.;
				lhs += scale * op.d<0>(a, p).value()[0] * b(p.components())[0];
				rhs += scale * x * op.evaluate(codifferential<1>(op, b), p).value().at({});
			}
			return lhs == 1 && rhs == 1;
		}
	} // namespace
	bool hodge_dirac()
	{
		if (!adjoint())
			return false;
		auto op = on_chart(cartesian<2>());
		auto p = *Coordinates<Cartesian<2>>::make({2}, {3});
		auto f = [](const auto& y)
		{
			return y[0] * y[0] + y[1] * y[1];
		};
		auto form = [=]<class V, class T>(const Element<V, T>& y)
		{
			FormSum<V, T> out;
			std::get<0>(out).at({}) = f(y);
			std::get<1>(out)[0] = y[1] * y[1];
			std::get<2>(out)[0] = y[0] * y[0];
			return out;
		};
		auto d = calculus::hodge_dirac(op, form);
		auto result = op.evaluate(calculus::hodge_dirac(op, d), p);
		return result && std::get<0>(*result).at({}) == -4 && std::get<1>(*result)[0] == -2 &&
		       std::get<1>(*result)[1] == 0 && std::get<2>(*result)[0] == -2 && op.laplacian(f, p) == 4 && greens();
	}
} // namespace almond::math::tests
