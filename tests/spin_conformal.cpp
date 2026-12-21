#include "almond/math/discrete/reconstruction.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool spin_conformal()
	{
		using namespace discrete;
		double previous = 1;
		for (Id n : {2, 4, 8, 16})
		{
			cases::Mesh input(cases::plane(n));
			auto& c = input.c;
			auto& x = input.x;
			auto m = Metric::from_positions(c, x).value();
			Spinors q;
			for (auto v : x)
				q.emplace_back(1 + .25 * v[0], 0, 0, -.25 * v[1]);
			auto edges = integrate_field(c, x, q).value();
			auto p = Reconstruction::prepare(c, m.weights).value().project(c, edges.edges).value();
			auto a = distortion(c, m, p.positions).value();
			if (!p.exact || !a.collapsed.empty() || a.mean_error >= .7 * previous || a.mean_error < 1e-5)
				return false;
			previous = a.mean_error;
			x[1] = x[0];
			if (distortion(c, m, x)->collapsed.empty())
				return false;
		}
		return true;
	}
} // namespace almond::math::tests
