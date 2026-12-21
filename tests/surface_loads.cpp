#include "almond/math/discrete/poisson.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool surface_loads()
	{
		using namespace discrete;
		cases::Mesh s(cases::square());
		auto& c = s.c;
		auto h = triangle_stars(c, s.x).value();
		auto k = h.stiffness(c).value();
		auto b = weak_load(c, std::array{Source::face(0, {.5, 0, .5})}).value();
		if (b != sp::Vector{.5, 0, .5, 0} || weak_load(c, std::array{Source::face(1, {.5, .5, 0})}).value() != b ||
		    weak_load(c, std::array{Source::vertex(0, .25), Source::vertex(0, .25), Source::vertex(2, .5)}).value() !=
		        b)
			return false;
		auto rho = density(*sp::Matrix::diagonal(h.weights[0]), b).value();
		if (std::abs(sp::dot(rho, h.weights[0]) - 1) > 1e-12 || std::abs(rho[0] - 1.5) > 1e-12 ||
		    std::abs(rho[2] - 1.5) > 1e-12)
			return false;
		auto flux = neumann_load(c, s.x, std::array{Flux{c.find(topology::Edge{1, 2})->id, 1}}).value();
		auto mixed = Poisson::prepare(c, k, h.weights[0], std::array<Id, 2>{0, 3}).value();
		auto m = mixed.solve(c, flux, sp::Vector{0, 0})->solution;
		if (!m.converged || std::abs(m.x[2] - 1) > 1e-12)
			return false;
		cases::Mesh disks(cases::two_disks());
		auto stars = triangle_stars(disks.c, disks.x).value();
		auto stiffness = stars.stiffness(disks.c).value();
		auto p = Poisson::prepare(disks.c, stiffness, stars.weights[0]).value();
		sp::Vector r{1, 0, 0, 0, -1, 0, 0, 0};
		if (p.solve(disks.c, r).error().components.size() != 2 || !p.solve(disks.c, r, {}, Compatibility::project))
			return false;
		r[1] = -1;
		r[5] = 1;
		auto u = p.solve(disks.c, r)->solution.x;
		for (Id i : {0uz, 4uz})
			if (std::abs(sp::dot(sp::Input{u}.subspan(i, 4), sp::Input{stars.weights[0]}.subspan(i, 4))) > 1e-12)
				return false;
		auto anchor =
			Poisson::prepare(disks.c, stiffness, stars.weights[0], {}, Gauge::anchor, std::array<Id, 2>{1, 5}).value();
		auto pinned = anchor.solve(disks.c, r)->solution.x;
		if (pinned[1] != 0 || pinned[5] != 0)
			return false;
		cases::Mesh grid(cases::plane(3));
		auto dirichlet = inspect(grid.c).loops[0];
		sp::Vector values;
		for (auto i : dirichlet)
			values.push_back(grid.x[i][0] + 2 * grid.x[i][1]);
		auto g = triangle_stars(grid.c, grid.x).value();
		auto potential = Poisson::prepare(grid.c, *g.stiffness(grid.c), g.weights[0], dirichlet)
		                     ->solve(grid.c, sp::Vector(16), values)
		                     .value();
		for (Id i = 0; i < 16; ++i)
			if (std::abs(potential.solution.x[i] - grid.x[i][0] - 2 * grid.x[i][1]) > 1e-11)
				return false;
		return true;
	}
} // namespace almond::math::tests
