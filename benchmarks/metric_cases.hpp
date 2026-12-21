#pragma once
#include "../tests/cases/discrete.hpp"
#include "almond/math/discrete/shape_from_metric.hpp"
namespace almond::math::benchmarks
{
	struct MetricCase
	{
		topology::Complex c = topology::Complex::surface(4, tests::cases::tetrahedron().faces).value();
		discrete::sp::Vector lengths = discrete::sp::Vector(6, 1);
		discrete::ShapeProblem prepare() const
		{
			return discrete::ShapeProblem::prepare(c, lengths).value();
		}
		discrete::ShapeProblem p = prepare();
		discrete::ShapeOptions options;
		explicit MetricCase(bool feedback)
		{
			if (feedback)
				options.feedback = .1;
		}
		auto energy() const
		{
			return frame_energy(p, p.initial, options.stages[0]).value();
		}
		auto run() const
		{
			return recover(c, p, options).value();
		}
		bool valid(const discrete::ShapeResult& r) const
		{
			return r.quality.lengths_ok && r.quality.rim.status == discrete::ClassStatus::matched &&
			       r.geometry.output.linear_error < 1e-10 && r.optimization.converged();
		}
	};
} // namespace almond::math::benchmarks
