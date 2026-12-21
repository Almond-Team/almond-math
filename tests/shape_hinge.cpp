#include <numbers>

#include "almond/math/discrete/shape_edges.hpp"
#include "almond/math/discrete/shape_solver.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool shape_hinge()
	{
		using namespace discrete;
		cases::Mesh input(cases::square());
		auto& c = input.c;
		auto& x = input.x;
		auto e = c.find(topology::Edge{0, 2})->id;
		auto lengths = edge_lengths(c, x).value();
		ShapeInput in;
		in.anchors = {{0, x[0]}, {2, x[2]}};
		for (double alpha : {0., std::numbers::pi / 2})
		{
			in.bends = {{e, alpha}};
			auto p = ShapeProblem::prepare(c, lengths, in).value();
			auto a = optimize(c, p).value();
			if (!a.converged() || !p.spin.check(c, p.metric))
				return false;
			auto r = project_frames(c, p, a.frames).value();
			auto& y = r.output.positions;
			auto m = Metric::from_positions(c, y).value();
			auto out = Embedding::prepare(c, m, y).value();
			if (std::abs(*out.dihedral[e] - alpha) > 1e-6 || linalg::length(y[0] - x[0]) > 1e-12 ||
			    linalg::length(y[2] - x[2]) > 1e-12)
				return false;
			for (Id i = 0; i < lengths.size(); ++i)
				if (std::abs(m.lengths[i] - lengths[i]) > 1e-6)
					return false;
		}
		in.anchors = {{0, x[0]}, {1, x[1] * 2.}};
		return ShapeProblem::prepare(c, lengths, in).error().reason == SpinError::constraint;
	}
} // namespace almond::math::tests
