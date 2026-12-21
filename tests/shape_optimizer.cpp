#include "almond/math/discrete/shape_solver.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool shape_optimizer()
	{
		using namespace discrete;
		cases::Mesh input(cases::square());
		auto& c = input.c;
		auto p = ShapeProblem::prepare(c, *edge_lengths(c, input.x)).value();
		ShapeOptions options;
		options.descent_steps = 2;
		options.refinement_steps = 0;
		auto a = optimize(c, p, options).value();
		if (a.stages.size() != 4 || !a.solves)
			return false;
		auto q = p.initial;
		for (auto& stage : a.stages)
		{
			if (pack(stage.initial) != pack(q))
				return false;
			double last = stage.history[0].energy;
			for (auto& s : stage.history)
			{
				if (s.energy > last + 1e-12 || s.unit_error > 1e-12)
					return false;
				last = s.energy;
			}
			q = stage.final_field;
		}
		options.descent_steps = 0;
		auto b = optimize(c, p, options).value();
		if (b.converged() || pack(b.frames) != pack(p.initial) || b.stages.back().stop != Stop::budget)
			return false;
		options.stages = {{1, 1, 1, 1}};
		options.refinement_steps = 32;
		auto good = optimize(c, p, options).value();
		if (!good.converged() || good.stages[0].history.size() < 2)
			return false;
		for (auto& s : good.stages[0].history)
			if (s.tangency > 1e-10)
				return false;
		auto r = unit(Quaternion{.1, .2, .3, .4});
		for (auto& v : p.initial)
			v = v * r;
		auto rotated = optimize(c, p, options).value();
		for (Id i = 0; i < 2; ++i)
			if (length(rotated.frames[i] - good.frames[i] * r) > 1e-8)
				return false;
		options.stages = {{0, 0, 1, 0}};
		auto bad = optimize(c, p, options).value();
		return !bad.converged() && bad.stages[0].stop == Stop::singular && bad.issue->reason == SpinError::rank &&
		       pack(bad.frames) == pack(p.initial);
	}
} // namespace almond::math::tests
