#include <cstdio>

#include "../../tests/cases/discrete.hpp"
#include "almond/math/discrete/shape_from_metric.hpp"
int main()
{
	using namespace almond::math;
	using namespace discrete;
	double previous = 1;
	for (Id n : {4uz, 8uz, 16uz})
	{
		tests::cases::Mesh input(tests::cases::plane(n));
		auto& c = input.c;
		auto m = Metric::from_positions(c, input.x).value();
		auto k = m.stiffness(c).value();
		sp::Constraints cond;
		cond.fixed = inspect(c).loops.front();
		sp::Vector exact, b, values;
		for (Id i = 0; i < input.x.size(); ++i)
		{
			auto v = input.x[i];
			double x = v[0] * v[0], y = v[1] * v[1];
			exact.push_back(x * x + y * y);
			b.push_back(-12 * (x + y) * m.area[i]);
		}
		for (auto i : cond.fixed)
			values.push_back(exact[i]);
		sp::Plan direct;
		direct.prepare(k, {}, cond).value();
		auto ref = direct.solve(b, values).value();
		auto error = [](sp::Input a, sp::Input b)
		{
			double e = 0;
			for (Id i = 0; i < a.size(); ++i)
				e = std::max(e, std::abs(a[i] - b[i]));
			return e;
		};
		double grid = error(exact, ref.x);
		if (!ref.converged || !(grid < previous))
			return 1;
		previous = grid;
		for (auto opt : {sp::Options{sp::Method::pcg, 1e-12, 1000}, sp::Options{sp::Method::pcg, 1e-4, 1000},
		                 sp::Options{sp::Method::pcg, 1e-8, 1000}, sp::Options{sp::Method::pcg, 1e-12, 1}})
		{
			if (n != 16 && (opt.tolerance != 1e-12 || opt.max_iterations != 1000))
				continue;
			sp::Plan plan;
			plan.prepare(k, opt, cond).value();
			auto y = plan.solve(b, values);
			if (opt.max_iterations == 1)
			{
				if (y || y.error() != sp::Error::iteration_limit)
					return 2;
				std::puts("one step: iteration_limit");
				continue;
			}
			if (!y || !y->converged || y->relative > opt.tolerance)
				return 3;
			std::printf("n=%zu tol=%g it=%zu grid=%g solve=%g rel=%g\n", n, opt.tolerance, y->iterations, grid,
			            error(ref.x, y->x), y->relative);
		}
	}
	tests::cases::Mesh ring(tests::cases::ring());
	for (int bit : {0, 1})
	{
		ShapeInput in;
		in.bits = {bit};
		auto loop = shape_from_metric(ring.c, *edge_lengths(ring.c, ring.x), in).value();
		auto q = loop.quality.components[0];
		std::printf("ring max=%g rms=%g period=%g stationary=%d status=%d class=%d\n", q.maximum, q.rms, q.period,
		            int(loop.optimization.converged()), int(loop.optimization.stages.back().stop),
		            int(loop.quality.rim.status));
		if (bit == 1 && (!loop.quality.lengths_ok || !loop.optimization.converged() ||
		                 loop.quality.rim.status != ClassStatus::matched || q.period > 1e-8))
			return 4;
		if (bit == 0 && (loop.optimization.converged() || loop.quality.rim.status != ClassStatus::changed))
			return 5;
	}
}
