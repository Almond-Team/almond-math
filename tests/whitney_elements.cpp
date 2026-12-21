#include "almond/math/calculus/integration.hpp"
#include "almond/math/discrete/whitney.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool whitney_elements()
	{
		using namespace discrete;
		cases::Mesh t(cases::tetrahedron());
		auto c = Complex::make<4>(4, std::array<topology::Tet, 1>{topology::Tet{0, 1, 2, 3}}).value();
		auto eq = [](double a, double b)
		{
			return std::abs(a - b) < 1e-11;
		};
		auto el = element<3>(c, t.x, 0).value();
		for (auto& f : whitney::dofs<3, 2>(c, 0))
		{
			for (Id j = 0; j < 4; ++j)
			{
				auto [a, b, d] = c.face(j);
				auto r = calculus::integrate_simplex<2>(std::array{t.x[a], t.x[b], t.x[d]},
				                                        [&](const Vec& p)
				                                        {
															return whitney::basis(
																el, f, {1 - p[0] - p[1] - p[2], p[0], p[1], p[2]});
														});
				if (!r || !eq(r.value, j == f.orientation.id ? 1 : 0))
					return false;
			}
			auto integral = calculus::integrate_simplex<3>(std::array{t.x[0], t.x[1], t.x[2], t.x[3]},
			                                               [&](const Vec&)
			                                               {
															   return whitney::derivative(el, f);
														   });
			if (!integral || !eq(integral.value, c.cell(2, f.orientation.id).cofaces[0].sign))
				return false;
		}
		auto invertible = [&](auto& mesh)
		{
			for (Id k = 0; k <= mesh.dimension(); ++k)
				if (!sp::solve(whitney::mass(mesh, t.x, k).value(), sp::Vector(mesh.count(k), 1))->converged)
					return false;
			return true;
		};
		if (!invertible(c) || !invertible(t.c))
			return false;
		cases::Mesh s(cases::square());
		if (!sp::solve(whitney::mass(s.c, s.x, 1).value(), sp::Vector(5, 1)))
			return false;
		auto w = Complex::surface(3, std::array<topology::Face, 1>{{{0, 1, 2}}}).value();
		auto tri = Positions{t.x}.first(3);
		auto v = linalg::make_vec(2., 3., 0.);
		auto z = flat(w, tri, std::array{v, v, v}).value();
		auto edge = [&](Id a, Id b)
		{
			auto e = w.find(topology::Edge{a, b}).value();
			return e.sign * z.values()[e.id];
		};
		auto y = sharp(w, tri, 0, {.2, .3, .5}, z).value();
		return edge(0, 1) == 2 && edge(1, 2) == 1 && edge(2, 0) == -3 && linalg::length(y - v) < 1e-12 &&
		       d(w, z)->values()[0] == 0;
	}
} // namespace almond::math::tests
