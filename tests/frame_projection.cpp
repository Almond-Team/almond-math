#include "almond/math/discrete/shape_edges.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool frame_projection()
	{
		using namespace discrete;
		cases::Mesh input(cases::two_disks());
		auto& c = input.c;
		auto& x = input.x;
		auto d = linalg::make_vec(3., 1., -2.);
		ShapeInput in;
		in.embedding = x;
		in.anchors = {{0, x[0] + d}, {4, x[4] - d}};
		auto p = ShapeProblem::prepare(c, *edge_lengths(c, x), in).value();
		auto r = project_frames(c, p, p.initial).value();
		if (!r.output.exact || sp::norm(r.mismatch) > 1e-12)
			return false;
		for (Id i = 0; i < 8; ++i)
			if (linalg::length(r.output.positions[i] - x[i] - (i < 4 ? d : -d)) > 1e-10)
				return false;
		for (Id e = 0; e < c.count(1); ++e)
		{
			auto [i, j] = c.edge(e);
			if (linalg::length(r.edges[e] - x[j] + x[i]) > 1e-12)
				return false;
		}
		return true;
	}
} // namespace almond::math::tests
