#include "almond/math/discrete/reconstruction.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool edge_projection()
	{
		using namespace discrete;
		cases::Mesh input(cases::two_disks());
		auto& c = input.c;
		auto& x = input.x;
		auto d = linalg::make_vec(3., 1., -2.);
		auto m = Metric::from_positions(c, x).value();
		auto e = edit(c, m, x, sp::Vector(4), {}, std::array{Anchor{0, x[0] + d}, Anchor{4, x[4] - d}});
		if (!e || !e->output.exact || !e->differential.regular() || std::abs(e->quality.mean_error) > 1e-10)
			return false;
		for (Id i = 0; i < 8; ++i)
			if (linalg::length(e->output.positions[i] - x[i] - (i < 4 ? d : -d)) > 1e-9)
				return false;
		cases::Mesh ring(cases::ring());
		auto& mesh = ring.c;
		auto plan = Reconstruction::prepare(mesh, sp::Vector(mesh.count(1), 1)).value();
		std::vector<Vec> edges;
		for (Id j = 0; j < mesh.count(1); ++j)
		{
			auto [a, b] = mesh.edge(j);
			auto u = ring.x[a], v = ring.x[b];
			edges.push_back(d * std::atan2(linalg::cross(u, v)[2], linalg::dot(u, v)));
		}
		auto r = plan.project(mesh, edges).value();
		if (r.exact || r.linear_error > 1e-9 || r.periods.size() != 1 || linalg::length(r.periods[0]) < 1)
			return false;
		for (auto& v : r.closure)
			if (linalg::length(v) > 1e-12)
				return false;
		edges[0] += d;
		auto next = plan.project(mesh, edges).value();
		for (auto& v : next.closure)
			if (linalg::length(v) > 1)
				return plan.counters().factorizations == 1;
		return false;
	}
} // namespace almond::math::tests
