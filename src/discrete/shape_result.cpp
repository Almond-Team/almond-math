#include "almond/math/discrete/shape_from_metric.hpp"
namespace almond::math::discrete
{
	SpinResult<RimReport> rim_bits(const Complex& c, const ShapeProblem& p, std::span<const Quaternion> q)
	{
		if (c.revision() != p.metric.topology)
			return spin_error(SpinError::stale);
		if (q.size() != c.count(2))
			return spin_error(SpinError::size);
		RimReport r;
		r.xi.resize(c.count(1));
		auto recovered = p.spin;
		for (auto& pair : p.pairs)
		{
			auto e = pair.edge;
			double value = inner(q[pair.j], complex_quat(p.spin.tau[e]) * q[pair.i]);
			if (!std::isfinite(value))
				return spin_error(SpinError::non_finite, 1, e);
			if (std::abs(value) < 1e-12)
			{
				r.ambiguous_edges.push_back(e);
				continue;
			}
			r.xi[e] = value < 0;
			if (value < 0)
				recovered.tau[e] = -recovered.tau[e];
		}
		if (!r.ambiguous_edges.empty())
		{
			r.status = ClassStatus::ambiguous;
			return r;
		}
		for (Id i = 0; i < c.count(0); ++i)
			if (!p.metric.boundary[i])
			{
				auto loop = vertex_loop(c, i);
				if (!loop)
					return spin_error(SpinError::topology, 0, i);
				auto parity = recovered.quadratic(c, p.metric, *loop);
				if (!parity)
					return std::unexpected(parity.error());
				if (*parity)
					r.defects.push_back(i);
			}
		auto g = tree_cotree(c, true);
		if (!g)
			return spin_error(SpinError::topology);
		for (auto& dual : g->dual_cycles)
		{
			auto path = dual_path(c, dual);
			if (!path)
				return std::unexpected(path.error());
			auto before = p.spin.quadratic(c, p.metric, *path), after = recovered.quadratic(c, p.metric, *path);
			if (!before || !after)
				return spin_error(SpinError::not_cycle);
			bool expected = *before;
			for (Id i = 0; i < dual.size(); ++i)
				if (dual[i] % 2 != 0 && r.xi[i].value_or(false))
					expected = !expected;
			if (*after != expected)
				return spin_error(SpinError::not_lifted);
			r.original.push_back(*before);
			r.recovered.push_back(*after);
		}
		if (r.recovered != r.original)
			r.status = ClassStatus::changed;
		if (!r.defects.empty())
			r.status = ClassStatus::vertex_defect;
		return r;
	}
	SpinResult<ShapeQuality> diagnose(const Complex& c, const ShapeProblem& p, const FrameProjection& g,
	                                  double tolerance)
	{
		if (c.revision() != p.metric.topology)
			return spin_error(SpinError::stale);
		if (!(tolerance >= 0) || !std::isfinite(tolerance))
			return spin_error(SpinError::invalid);
		auto& y = g.output;
		auto& x = y.positions;
		auto cycles = tree_cotree(c);
		if (!cycles)
			return spin_error(SpinError::topology);
		if (x.size() != c.count(0) || g.mismatch.size() != c.count(1) || y.closure.size() != c.count(2) ||
		    y.reactions.size() != p.projection.fixed_ids().size() || cycles->cycles.size() != y.periods.size())
			return spin_error(SpinError::size);
		auto report = inspect(c);
		ShapeQuality r;
		r.components.resize(report.components);
		auto component = [&](Id v) -> ComponentError&
		{
			return r.components[report.vertex_component[v]];
		};
		for (Id e = 0; e < c.count(1); ++e)
		{
			auto [i, j] = c.edge(e);
			auto& a = component(i);
			double d = std::abs(linalg::length(x[i] - x[j]) / p.metric.lengths[e] - 1);
			if (!std::isfinite(d))
				return spin_error(SpinError::non_finite, 1, e);
			a.maximum = std::max(a.maximum, d);
			a.rms += d * d;
			++a.count;
			a.mismatch = std::max(a.mismatch, g.mismatch[e]);
			if (d > tolerance)
				r.lengths_ok = false;
		}
		for (auto& a : r.components)
			if (a.count)
				a.rms = std::sqrt(a.rms / static_cast<double>(a.count));
		Spinors fitted;
		for (Id i = 0; i < c.count(2); ++i)
		{
			auto& a = component(c.face(i)[0]);
			a.closure = std::max(a.closure, linalg::length(y.closure[i]));
			auto fit = fit_face(c, p.metric, i, x);
			if (!fit)
				r.collapsed.push_back(i);
			else
				fitted.push_back(fit->frame);
		}
		for (Id k = 0; k < y.periods.size(); ++k)
		{
			auto& a = component(c.edge(cycles->generators[k])[0]);
			a.period = std::max(a.period, linalg::length(y.periods[k]));
		}
		for (Id k = 0; k < y.reactions.size(); ++k)
		{
			auto& a = component(p.projection.fixed_ids()[k]);
			a.reaction = std::max(a.reaction, linalg::length(y.reactions[k]));
		}
		if (!r.collapsed.empty())
			r.rim.status = ClassStatus::collapsed;
		else
		{
			auto rim = rim_bits(c, p, fitted);
			if (!rim)
				return std::unexpected(rim.error());
			r.rim = std::move(*rim);
		}
		return r;
	}
	SpinResult<ShapeResult> recover(const Complex& c, const ShapeProblem& p, const ShapeOptions& o)
	{
		auto a = optimize(c, p, o);
		if (!a)
			return std::unexpected(a.error());
		auto g = project_frames(c, p, a->frames);
		if (!g)
			return std::unexpected(g.error());
		++a->projections;
		auto d = diagnose(c, p, *g, o.length_tolerance);
		if (!d)
			return std::unexpected(d.error());
		return ShapeResult{p.bits, p.seed, std::move(*a), std::move(*g), std::move(*d)};
	}
	SpinResult<ShapeResult> shape_from_metric(const Complex& c, sp::Input lengths, const ShapeInput& in,
	                                          const ShapeOptions& o)
	{
		auto p = ShapeProblem::prepare(c, lengths, in);
		if (!p)
			return std::unexpected(p.error());
		return recover(c, *p, o);
	}
} // namespace almond::math::discrete
