#include "almond/math/discrete/reconstruction.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool spin_examples()
	{
		using namespace discrete;
		cases::Mesh input(cases::sphere());
		auto& c = input.c;
		auto m = Metric::from_positions(c, input.x).value();
		auto op = SurfaceDirac::prepare(c, m, input.x).value();
		auto y = input.x;
		for (auto& v : y)
			v = linalg::make_vec(2 * v[1], -2 * v[0], 2 * v[2] + 3);
		auto sim = from_example(c, m, op, input.x, y);
		if (!sim || sp::norm(sim->rho) > 1e-12 || std::abs(length(sim->mu[0]) - std::sqrt(2.)) > 1e-12)
			return false;
		y[0][2] += .4;
		auto ex = from_example(c, m, op, input.x, y).value();
		auto result = edit(c, m, input.x, ex.rho, {}, {}, ex.mu);
		sp::Vector rho(c.count(2));
		rho[0] = .4;
		auto local = edit(c, m, input.x, rho);
		if (!local || local->output.positions.size() != input.x.size() || local->field.residual.size() != rho.size() ||
		    local->output.relative_error <= 1e-8 || !local->quality.collapsed.empty())
			return false;
		if (!result || sp::norm(ex.rho) < 1e-4 || result->field.eigen_residual.front() > 1e-8)
			return false;
		y[1] = y[0];
		if (from_example(c, m, op, input.x, y).error().reason != SpinError::rank ||
		    op.density_change(Spinors(y.size())).error().reason != SpinError::ambiguous)
			return false;
		y.pop_back();
		return from_example(c, m, op, input.x, y).error().reason == SpinError::size;
	}
} // namespace almond::math::tests
