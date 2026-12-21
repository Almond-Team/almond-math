#include "almond/math/discrete/shape_edges.hpp"
#include "almond/math/discrete/shape_solver.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool shape_feedback()
	{
		using namespace discrete;
		cases::Mesh ring(cases::ring());
		auto& c = ring.c;
		auto p = ShapeProblem::prepare(c, *edge_lengths(c, ring.x)).value();
		auto r = project_frames(c, p, p.initial).value();
		if (r.output.exact || r.output.periods.size() != 1 || linalg::length(r.output.periods.front()) < .01)
			return false;
		auto fitted = fit_frames(c, p.metric, r.output.positions, p.initial).value();
		auto limit = correct_frames(c, p.metric, r, .1, 0).value();
		for (Id i = 0; i < limit.size(); ++i)
			if (length(limit[i] - fitted[i]) > 1e-12)
				return false;
		r.oriented[0] = fitted[0] * basis_spin(1);
		auto tie = correct_frames(c, p.metric, r, .1, 0);
		if (tie || tie.error().reason != SpinError::ambiguous || tie.error().id != 0)
			return false;
		auto f = c.face(0);
		r.output.positions[f[0]] = r.output.positions[f[1]];
		if (correct_frames(c, p.metric, r, .1, 0).error().reason != SpinError::rank)
			return false;
		ShapeOptions o;
		o.descent_steps = 1;
		o.refinement_steps = 0;
		o.stages.resize(2);
		auto plain = optimize(c, p, o).value();
		o.feedback = .5;
		auto a = optimize(c, p, o).value();
		return !a.issue && a.projections == 2 && a.stages[0].history.back().projection_error > 0 &&
		       pack(plain.stages[1].initial) != pack(a.stages[1].initial) &&
		       pack(a.stages[0].final_field) == pack(a.stages[1].initial);
	}
} // namespace almond::math::tests
