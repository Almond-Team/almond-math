#include <numbers>

#include "almond/math/discrete/shape_from_metric.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool rim_diagnostics()
	{
		using namespace discrete;
		cases::Mesh ring(cases::ring());
		auto& c = ring.c;
		ShapeInput in;
		in.embedding = ring.x;
		in.bits = {1};
		auto p = ShapeProblem::prepare(c, *edge_lengths(c, ring.x), in).value();
		ShapeOptions options;
		options.descent_steps = options.refinement_steps = 0;
		if (recover(c, p, options).error().reason != SpinError::antipodal)
			return false;
		auto out = project_frames(c, p, p.initial).value();
		auto quality = diagnose(c, p, out, 1e-8).value();
		auto& r = quality.rim;
		if (r.status != ClassStatus::changed || r.original[0] == r.recovered[0] || !quality.lengths_ok ||
		    quality.components[0].period > 1e-10)
			return false;
		auto& e = p.pairs[0];
		auto q = p.initial;
		q[e.j] = basis_spin(1) * e.transition * q[e.i];
		if (rim_bits(c, p, q)->status != ClassStatus::ambiguous)
			return false;
		cases::Mesh disk(cases::plane(2));
		in.embedding = disk.x;
		in.bits.clear();
		auto t = ShapeProblem::prepare(disk.c, *edge_lengths(disk.c, disk.x), in).value();
		auto loop = vertex_loop(disk.c, 4).value();
		auto edge = common_edge(disk.c, loop[0], loop[1]).value();
		for (Id i = 1; i + 1 < loop.size(); ++i)
			t.initial[loop[i]] =
				t.initial[loop[i]] * complex_quat(phase(std::numbers::pi * static_cast<double>(loop.size() - 1 - i) /
				                                        static_cast<double>(loop.size() - 1)));
		auto invalid = rim_bits(disk.c, t, t.initial).value();
		return invalid.status == ClassStatus::vertex_defect && invalid.defects == std::vector<Id>{4} &&
		       invalid.xi[edge] == true;
	}
} // namespace almond::math::tests
