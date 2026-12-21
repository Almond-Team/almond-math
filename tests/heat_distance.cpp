#include "almond/math/discrete/heat.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool heat_distance()
	{
		using namespace discrete;
		cases::Mesh disks(cases::two_disks());
		auto& c = disks.c;
		auto plan = HeatPlan::prepare(c, disks.x).value();
		auto a = Source::face(0, {.5, 0, .5}), b = Source::face(1, {.5, .5, 0});
		auto x = plan.distance(c, std::array{a}).value(), y = plan.distance(c, std::array{b}).value();
		for (Id i = 0; i < 4; ++i)
			if (x.values[i] != y.values[i] || x.available[i + 4] || !x.zero_gradient[2] || !x.zero_gradient[3])
				return false;
		if (std::abs(a.sample(c, x.values)) > 1e-12 || plan.factorizations() != 2 || HeatPlan::prepare(c, disks.x, {0}))
			return false;
		auto many = plan.distance(c, std::array{Source::vertex(0), Source::vertex(2)}).value();
		if (std::abs(std::min(many.values[0], many.values[2])) > 1e-12 ||
		    plan.distance(c, std::array{Source::vertex(0, -1)}))
			return false;
		double first = 0;
		for (Id n : {4uz, 8uz, 16uz})
		{
			cases::Mesh m(cases::plane(n));
			auto h = HeatPlan::prepare(m.c, m.x).value();
			auto p = m.x.size() / 2;
			auto z = h.distance(m.c, std::array{Source::vertex(p)}).value();
			if (z.values[p] != 0 || z.heat_relative > 1e-12 || z.poisson_relative > 1e-12 || h.factorizations() != 2)
				return false;
			double err = 0;
			for (Id i = 0; i < m.x.size(); ++i)
			{
				auto e = z.values[i] - linalg::length(m.x[i] - m.x[p]);
				err += e * e;
			}
			err = std::sqrt(err / double(m.x.size()));
			if (n == 4)
				first = err;
			if (n == 16 && !(err < first))
				return false;
		}
		return true;
	}
} // namespace almond::math::tests
