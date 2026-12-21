#include "almond/math/calculus/integration.hpp"
#include "almond/math/coordinates/atlas.hpp"
#include "almond/math/discrete/poisson.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool stokes_solution()
	{
		using namespace coordinates;
		using namespace discrete;
		using V = VectorSpace<2>;
		auto f = chart<Cartesian<2>, 2>(
			[](const auto& y)
			{
				return linalg::make_vec(y[0] + y[0] + y[1], y[1]);
			});
		auto flat = cartesian<2>();
		auto area = [](const auto&)
		{
			exterior::Form<V, 2, double> form;
			form[0] = 1;
			return form;
		};
		auto box = calculus::Box<2>{{0, 0}, {1, 1}};
		auto expected = calculus::integrate_form(f, box, area);
		if (!expected || std::abs(expected.value - 2) > 1e-12)
			return false;
		for (Id n : {2, 4, 8})
		{
			cases::Mesh input(cases::plane(n));
			auto& c = input.c;
			auto& x = input.x;
			for (auto& v : x)
			{
				auto args = decltype(f)::Arguments::make({v[0]}, {v[1]}).value();
				auto p = transition(f, flat, args).value().point.components();
				v = linalg::make_vec(p[0], p[1], 0.);
			}
			auto h = triangle_stars(c, x).value();
			auto pins = inspect(c).loops.front();
			sp::Vector values;
			for (auto i : pins)
				values.push_back(x[i][0]);
			auto k = p1_stiffness(c, x).value();
			auto phi = Poisson::prepare(c, k, h.weights[0], pins)->solve(c, sp::Vector(x.size()), values)->solution;
			if (!phi.converged || std::abs(sp::dot(phi.x, *k.apply(phi.x)) - expected.value) > 1e-10)
				return false;
			sp::Vector edges;
			for (Id e = 0; e < c.count(1); ++e)
			{
				auto [i, j] = c.edge(e);
				edges.push_back(.5 * (phi.x[i] + phi.x[j]) * (x[j][1] - x[i][1]));
			}
			auto form = Cochain<1>::make(c, std::move(edges)).value();
			auto derivative = d(c, form).value();
			for (Id i = 0; i < c.count(2); ++i)
			{
				auto cell = element<2>(c, x, i).value();
				auto [a, b, z] = c.face(i);
				auto grad = cell.gradient({phi.x[a], phi.x[b], phi.x[z]});
				if (linalg::length(grad - linalg::make_vec(1., 0., 0.)) > 1e-10 ||
				    std::abs(derivative.values()[i] - cell.measure) > 1e-12)
					return false;
			}
			for (int sign : {1, -1})
			{
				topology::Chain chain(c.count(2), sign);
				auto line = form.pair(c, *topology::boundary(c, 2, chain)).value();
				if (std::abs(line - sign * expected.value) > 1e-11 ||
				    std::abs(line - derivative.pair(c, chain).value()) > 1e-11)
					return false;
			}
		}
		return true;
	}
} // namespace almond::math::tests
