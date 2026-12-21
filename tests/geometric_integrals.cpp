#include "almond/math/calculus/dirac_delta.hpp"
#include "almond/math/calculus/geometric_quadrature.hpp"
#include "almond/math/coordinates/atlas.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool geometric_integrals()
	{
		using namespace coordinates;
		using namespace calculus;
		using V = VectorSpace<2>;
		using X = Element<V, double>;
		constexpr auto pi = std::numbers::pi;
		auto same = [](double a, double b)
		{
			return std::abs(a - b) < 1e-7;
		};
		auto one = [](const auto&)
		{
			return 1.;
		};
		auto xdy = [](const X& x)
		{
			exterior::Form<V, 1, double> f;
			f[1] = x[0];
			return f;
		};
		auto area = [](const X&)
		{
			exterior::Form<V, 2, double> f;
			f[0] = 1;
			return f;
		};

		std::size_t visits = 0;
		auto counted = [&](const auto&)
		{
			++visits;
			return 1.;
		};
		auto line = quadrature::integrate(Box<1>{{0}, {1}}, Quadrature<double>{}, counted);
		if (!line || line.evaluations != 8 || visits != 8)
			return false;
		auto patch = quadrature::integrate(Box<2>{{0, 0}, {1, 1}}, Quadrature<double>{}, counted);
		if (!patch || patch.evaluations != 34 || visits != 42)
			return false;
		auto pol = polar<>();
		auto circle = restrict_axes<1>(pol, *decltype(pol)::Arguments::make({1}, {1}));
		auto scaled = chart<Cartesian<1>, 2>(
			[](const auto& y)
			{
				using std::cos;
				using std::sin;
				auto t = y[0] + y[0];
				return linalg::make_vec<std::remove_cvref_t<decltype(t)>>(cos(t), sin(t));
			});
		for (auto box : {Box<1>{{0}, {2 * pi}}, Box<1>{{2 * pi}, {0}}})
		{
			auto l = integrate_density(circle, box, one);
			auto f = integrate_form(circle, box, xdy);
			if (!l || !f || !same(l.value, 2 * pi) || !same(f.value, box.from[0] == 0 ? pi : -pi))
				return false;
		}
		if (!same(integrate_form(scaled, {{0}, {pi}}, xdy).value, pi))
			return false;
		auto sp = spherical<>();
		auto sphere = restrict_axes<1, 2>(sp, *decltype(sp)::Arguments::make({2}, {1}, {1}));
		auto parabola = chart<Cartesian<1>, 2>(
			[](const auto& y)
			{
				return linalg::make_vec<std::remove_cvref_t<decltype(y[0])>>(y[0], y[0] * y[0]);
			});
		using Rule = quadrature::Rule;
		for (auto method : {Rule::gauss5, Rule::gauss35, Rule::kronrod15, Rule::clenshaw_curtis, Rule::tanh_sinh})
		{
			quadrature::Options<double> o{method};

			for (auto b : {Box<1>{{0}, {1}}, Box<1>{{1}, {0}}})
			{
				std::array<Box<1>, 4> sections{};
				for (unsigned i = 0; i < 4; i++)
					sections[i] = {{std::lerp(b.from[0], b.to[0], i / 4.)},
					               {std::lerp(b.from[0], b.to[0], (i + 1) / 4.)}};
				auto form = integrate_forms(parabola, sections, xdy, o);
				auto len = integrate_densities(parabola, sections, one, o);
				if (!form || !len || !same(form.value, b.from[0] == 0 ? 2. / 3 : -2. / 3) ||
				    !same(len.value, std::sqrt(5.) / 2 + std::asinh(2.) / 4) ||
				    len.error.has_value() == (method == Rule::gauss5))
					return false;
			}
		}
		std::array parts{Box<2>{{0, 0}, {pi, pi}}, Box<2>{{0, pi}, {pi, 2 * pi}}};
		auto shortfall = integrate_densities(sphere, parts, one, {Rule::kronrod15, 1e-7, 0, 225});
		auto whole = integrate_densities(sphere, parts, one);
		if (shortfall.status != quadrature::Status::budget || shortfall.evaluations != 225 || !whole ||
		    !same(whole.value, 16 * pi))
			return false;
		IntegralSum<double> sum;
		auto first = integrate_density(sphere, {{0, 0}, {pi, pi}}, one, {1e-6, 100000});
		if (!sum.insert(1, first) || sum.insert(1, first))
			return false;
		sum.insert(2, integrate_density(sphere, {{0, pi}, {pi, 2 * pi}}, one, {1e-6, 100000}));
		if (!sum.total() || !same(sum.total().value, 16 * pi) ||
		    integrate_density(sphere, {{0, 0}, {pi, pi}}, one, {1e-6, 10}).status != IntegrationStatus::budget)
			return false;
		std::array<X, 4> square{X{}, linalg::make_vec<double>(1., 0.), linalg::make_vec<double>(1., 1.),
		                        linalg::make_vec<double>(0., 1.)};
		std::array<std::array<std::size_t, 3>, 2> faces{{{0, 1, 2}, {0, 2, 3}}};
		auto bd = integrate_boundary<V, double>(square, faces, xdy);
		double s{};
		for (auto [a, b, c] : faces)
			s += integrate_simplex<2>(std::array{square[a], square[b], square[c]}, area).value;
		if (!bd || !same(bd.value, 1) || !same(s, bd.value) || bd.evaluations != 32)
			return false;
		auto flat = cartesian<2>();
		auto signed_map = polar<double, void, SignedAzimuth>();
		auto x = *decltype(flat)::Arguments::make({2}, {0});
		auto tr = transition(flat, signed_map, x).value();
		auto test = [&](auto map, auto p, auto v, double density)
		{
			DiracDelta<decltype(map)> source{p, 3};
			auto f = [&](const auto& u)
			{
				auto y = map.formula(u);
				return y[0] * y[0] + y[1] * y[1];
			};
			auto op = on_chart(map);
			auto derivative = source.derivative(op, f, v, Regularity::differentiable);
			std::array sources{source, source};
			return same(source.act(map, f).value(), 12) && same(*derivative, -12) &&
			       same(source.density_weight(map).value(), density) &&
			       same(point_load<decltype(map)>(map, sources, f).value(), 24) &&
			       source.derivative(op, f, v, Regularity::continuous).error() == NumericError::unavailable;
		};
		auto dx = local::direction<double, decltype(flat)::Local>(0);
		auto bounded = chart<Cartesian<2>, 2>(flat.formula, nullptr,
		                                      [](const auto& y)
		                                      {
												  return y[0] < 1;
											  });
		return test(flat, x, dx, 3) && test(signed_map, tr.point, tr.push(dx), 1.5) &&
		       DiracDelta<decltype(bounded)>{x}.act(bounded, one).error() == NumericError::out_of_range;
	}
} // namespace almond::math::tests
