#include "almond/math/discrete/cage.hpp"
#include "almond/math/discrete/shape_from_metric.hpp"
#include "cases/discrete.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool surface_consumers()
	{
		using namespace discrete;
		for (auto s : {cases::plane(2), cases::two_disks(), cases::ring()})
		{
			cases::Mesh input(s);
			auto& c = input.c;
			auto& x = input.x;
			auto report = inspect(c);
			std::vector<Vec> controls, pose;
			std::vector<Binding> bindings;
			std::vector<Anchor> anchors;
			auto target = [&](Id i)
			{
				return x[i] + linalg::make_vec(2., double(report.vertex_component[i]) - 1., 0.);
			};
			std::vector<bool> fixed(report.components);
			for (auto& path : report.loops)
				for (Id i : path)
				{
					bindings.push_back({i, {controls.size()}});
					controls.push_back(x[i]);
					pose.push_back(target(i));
					if (!fixed[report.vertex_component[i]])
						anchors.push_back({i, target(i)});
					fixed[report.vertex_component[i]] = true;
				}
			auto cage = Cage::prepare(2, c, x, controls, bindings).value();
			auto deformed = cage.deform(x, pose).value();
			auto m = Metric::from_positions(c, x).value();
			auto local = edit(c, m, x, sp::Vector(c.count(2)), {}, anchors);
			ShapeInput in;
			in.anchors = anchors;
			in.embedding = x;
			auto shape = shape_from_metric(c, m.lengths, in);
			if (!local || !shape || !shape->optimization.converged() || !shape->quality.lengths_ok ||
			    shape->quality.rim.status != ClassStatus::matched || !local->output.exact ||
			    !shape->geometry.output.exact || !local->differential.regular())
				return false;
			if (shape->quality.components.size() != report.components ||
			    local->output.periods.size() != shape->geometry.output.periods.size())
				return false;
			for (auto& d : shape->quality.components)
				if (d.maximum > 1e-8 || d.period > 1e-8 || d.closure > 1e-8)
					return false;
			for (auto& v : local->output.periods)
				if (linalg::length(v) > 1e-9)
					return false;
			for (auto& y : {deformed.positions, local->output.positions, shape->geometry.output.positions})
			{
				auto quality = distortion(c, m, y).value();
				if (!quality.collapsed.empty() || std::abs(quality.mean_error) > 1e-9)
					return false;
				auto lengths = edge_lengths(c, y).value();
				for (Id e = 0; e < lengths.size(); ++e)
					if (std::abs(lengths[e] - m.lengths[e]) > 1e-8)
						return false;
				for (Id i = 0; i < y.size(); ++i)
					if (linalg::length(y[i] - target(i)) > 1e-8)
						return false;
			}
		}
		return true;
	}
} // namespace almond::math::tests
