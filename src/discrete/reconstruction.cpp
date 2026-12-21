#include "almond/math/discrete/reconstruction.hpp"
namespace almond::math::discrete
{
	SpinResult<Reconstruction> Reconstruction::prepare(const Complex& c, sp::Input weights,
	                                                   std::span<const Anchor> anchors, Positions origin)
	{
		auto report = inspect(c);
		if (!report.valid())
			return spin_error(SpinError::topology);
		if ((!origin.empty() && origin.size() != c.count(0)) || weights.size() != c.count(1))
			return spin_error(SpinError::size);
		Reconstruction r;
		r.revision_ = c.revision();
		sp::Constraints cond;
		std::vector<bool> fixed(c.count(0)), seen(report.components);
		for (auto& a : anchors)
		{
			auto i = a.vertex;
			if (i >= fixed.size() || fixed[i] || !std::isfinite(linalg::length(a.position)))
				return spin_error(SpinError::constraint, 0, i);
			fixed[i] = true;
			seen[report.vertex_component[i]] = true;
			cond.fixed.push_back(i);
			r.fixed_.push_back(a.position);
		}
		for (Id i = 0; i < fixed.size(); ++i)
			if (!seen[report.vertex_component[i]])
			{
				seen[report.vertex_component[i]] = true;
				cond.fixed.push_back(i);
				r.fixed_.push_back(origin.empty() ? Vec{} : origin[i]);
			}
		auto cycles = tree_cotree(c);
		if (!cycles)
			return spin_error(SpinError::topology);
		r.cycles_ = std::move(cycles->cycles);
		r.weights_.assign(weights.begin(), weights.end());
		auto k = weighted_stiffness(c, weights);
		if (!k || !r.plan_.prepare(*k, {}, cond))
			return spin_error(SpinError::weights);
		return r;
	}
	SpinResult<Projection> Reconstruction::project(const Complex& c, Positions edges, Positions targets,
	                                               double tolerance) const
	{
		if (revision_ != c.revision())
			return spin_error(SpinError::stale);
		if (targets.empty())
			targets = fixed_;
		if (edges.size() != weights_.size() || targets.size() != fixed_.size())
			return spin_error(SpinError::size);
		if (!(tolerance >= 0) || !std::isfinite(tolerance))
			return spin_error(SpinError::invalid);
		Projection r;
		r.positions.resize(c.count(0));
		r.reactions.resize(targets.size());
		r.closure.resize(c.count(2));
		r.periods.resize(cycles_.size());
		std::vector<Vec> rhs(c.count(0));
		for (Id e = 0; e < edges.size(); ++e)
		{
			if (!std::isfinite(linalg::length(edges[e])))
				return spin_error(SpinError::non_finite, 1, e);
			for (auto a : c.cell(1, e).boundary)
				rhs[a.id] += edges[e] * (weights_[e] * a.sign);
			for (auto a : c.cell(1, e).cofaces)
				r.closure[a.id] += edges[e] * static_cast<double>(a.sign);
			for (Id k = 0; k < cycles_.size(); ++k)
				r.periods[k] += edges[e] * static_cast<double>(cycles_[k][e]);
		}
		sp::Workspace work;
		for (Id j = 0; j < 3; ++j)
		{
			sp::Vector b, values;
			for (auto& v : rhs)
				b.push_back(v[j]);
			for (auto& v : targets)
				values.push_back(v[j]);
			auto y = plan_.solve(b, work, values);
			if (!y || !y->converged)
				return spin_error(SpinError::solver);
			r.linear_error = std::max(r.linear_error, y->relative);
			for (Id i = 0; i < b.size(); ++i)
				r.positions[i][j] = y->x[i];
			for (Id i = 0; i < targets.size(); ++i)
				r.reactions[i][j] = y->reactions[i];
		}
		double norm = 0, error = 0;
		for (Id e = 0; e < edges.size(); ++e)
		{
			auto [i, j] = c.edge(e);
			auto d = r.positions[j] - r.positions[i] - edges[e];
			r.residuals.push_back(d);
			norm += linalg::dot(edges[e], edges[e]);
			error += linalg::dot(d, d);
		}
		r.relative_error = std::sqrt(norm > 0 ? error / norm : error);
		r.exact = r.relative_error <= tolerance;
		return r;
	}
	SpinResult<SpinEdit> edit(const Complex& c, const Metric& m, Positions x, sp::Input rho,
	                          std::span<const TangentCondition> boundary, std::span<const Anchor> anchors,
	                          std::span<const Quaternion> reference, sp::Input weights)
	{
		auto op = SurfaceDirac::prepare(c, m, x);
		if (!op)
			return std::unexpected(op.error());
		auto p = SpinPencil::prepare(c, *op, rho, boundary);
		if (!p)
			return std::unexpected(p.error());
		auto field = minimize(*p, reference);
		if (!field)
			return std::unexpected(field.error());
		auto edges = integrate_field(c, x, field->lambda);
		if (!edges)
			return std::unexpected(edges.error());
		auto plan = Reconstruction::prepare(c, weights.empty() ? sp::Input(m.weights) : weights, anchors, x);
		if (!plan)
			return std::unexpected(plan.error());
		auto result = plan->project(c, edges->edges);
		if (!result)
			return std::unexpected(result.error());
		auto quality = distortion(c, m, result->positions);
		if (!quality)
			return std::unexpected(quality.error());
		return SpinEdit{std::move(*field), std::move(*edges), std::move(*result), std::move(*quality)};
	}
} // namespace almond::math::discrete
