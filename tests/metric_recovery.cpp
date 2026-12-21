#include "almond/math/discrete/shape_from_metric.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool metric_recovery()
	{
		using namespace discrete;
		auto tri = Complex::surface(3, std::array<topology::Face, 1>{topology::Face{0, 1, 2}}).value();
		auto t = shape_from_metric(tri, sp::Vector{3, 4, 5}).value();
		if (!t.quality.lengths_ok ||
		    std::abs(Metric::from_positions(tri, t.geometry.output.positions)->faces[0].area - 6) > 1e-10)
			return false;
		auto tetra = Complex::surface(4, cases::tetrahedron().faces).value();
		sp::Vector lengths(6, 1);
		auto a = shape_from_metric(tetra, lengths).value();
		if (!a.quality.lengths_ok || !a.optimization.converged() || a.quality.rim.status != ClassStatus::matched ||
		    a.seed != 42)
			return false;
		auto b = shape_from_metric(tetra, lengths).value();
		if (pack(a.optimization.frames) != pack(b.optimization.frames) || b.quality.components[0].maximum > 1e-6)
			return false;
		cases::Mesh ring(cases::ring());
		auto l = edge_lengths(ring.c, ring.x).value();
		auto loop = shape_from_metric(ring.c, l).value();
		if (loop.bits.size() != 1 || loop.geometry.output.periods.size() != 1 ||
		    !std::isfinite(loop.quality.components.front().rms))
			return false;
		ShapeOptions o;
		o.descent_steps = o.refinement_steps = 0;
		auto stopped = shape_from_metric(tetra, lengths, {}, o).value();
		if (stopped.optimization.converged() || stopped.optimization.stages.back().stop != Stop::budget)
			return false;
		o.stages = {{0, 0, 0, 0}};
		auto poor = shape_from_metric(tetra, lengths, {}, o).value();
		return poor.optimization.converged() && !poor.quality.lengths_ok && poor.quality.components[0].rms > 1e-4;
	}
} // namespace almond::math::tests
