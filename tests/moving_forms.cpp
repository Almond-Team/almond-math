#include "almond/math/calculus/forms.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace coordinates;
		using namespace calculus;
		using namespace exterior;
		template <Method M>
		bool naturality()
		{
			auto polar_map = polar<>();
			auto op = on_chart<M>(polar_map, 0.001);
			auto p = *Coordinates<Polar<>>::make({2}, {1});
			auto a = []<class V, class T>(const Element<V, T>& y)
			{
				Form<V, 1, T> w;
				w[1] = y[0];
				return w;
			};
			auto y = pullback_field(op, polar_map.formula, a);
			auto z = op.template d<1>(y, p).value();
			auto w = op.template d<1>(a, p).value();
			auto top = op.template d<2>(op.template d<1>(a), p).value();
			return std::abs(z[0] - 2) < 1e-5 && std::abs(w[0] - 1) < 1e-6 && top.size == 0;
		}
		template <Method M>
		bool leibniz()
		{
			auto op = on_chart<M>(cartesian<3>(), 0.001);
			auto p = *Coordinates<Cartesian<3>>::make({2}, {1}, {3});
			auto a = []<class V, class T>(const Element<V, T>& y)
			{
				Form<V, 1, T> w;
				w[1] = y[0];
				return w;
			};
			auto b = []<class V, class T>(const Element<V, T>& y)
			{
				Form<V, 1, T> w;
				w[0] = y[2];
				return w;
			};
			auto lhs = op.template d<2>(
							 [=](const auto& y)
							 {
								 return wedge(a(y), b(y));
							 },
							 p)
			               .value();
			auto rhs = wedge(op.template d<1>(a, p).value(), b(p.components())) -
			           wedge(a(p.components()), op.template d<1>(b, p).value());
			return std::abs(lhs[0] + 2) < 1e-8 && std::abs(rhs[0] - lhs[0]) < 1e-8;
		}
		bool cartan()
		{
			auto op = on_chart(cartesian<2>());
			auto p = *Coordinates<Cartesian<2>>::make({2}, {3});
			auto x = [](const auto& v)
			{
				return v;
			};
			auto y = []<class V, class B>(const Element<V, B>&)
			{
				return local::direction<B, V>(0);
			};
			auto area = []<class V, class T>(const Element<V, T>&)
			{
				return *basis_element<dual_t<V>, 2, T>(0);
			};
			auto i = interior(p.components(), area(p.components()));
			auto lie = op.evaluate(lie_derivative<2>(op, x, area), p);
			auto bracket = op.evaluate(lie_bracket(op, x, y), p);
			return i[0] == -3 && i[1] == 2 && lie && (*lie)[0] == 2 && bracket && (*bracket)[0] == -1;
		}
	} // namespace
	bool moving_forms()
	{
		return naturality<Method::forward_ad>() && naturality<Method::central_difference>() &&
		       leibniz<Method::forward_ad>() && leibniz<Method::central_difference>() && cartan();
	}
} // namespace almond::math::tests
