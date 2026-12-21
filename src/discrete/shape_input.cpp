#include <random>

#include "almond/math/discrete/shape_energy.hpp"
namespace almond::math::discrete
{
	SpinResult<ShapeProblem> ShapeProblem::prepare(const Complex& c, sp::Input lengths, const ShapeInput& in)
	{
		auto metric_result = Metric::from_lengths(c, lengths);
		if (!metric_result)
			return spin_error(SpinError::invalid, metric_result.error().degree, metric_result.error().id);
		ShapeProblem p{};
		auto& m = p.metric;
		m = std::move(*metric_result);
		auto base = SpinStructure::build(c, m);
		if (!base)
			return std::unexpected(base.error());
		if (!in.field.empty() && !in.embedding.empty())
			return spin_error(SpinError::invalid);
		auto spin = in.embedding.empty() ? base : SpinStructure::extract(c, m, in.embedding);
		if (!spin)
			return std::unexpected(spin.error());
		if (!in.bits.empty())
			spin = spin->select(c, m, in.bits);
		if (!spin)
			return std::unexpected(spin.error());
		p.spin = std::move(*spin);
		auto bits = base->compare(c, m, p.spin);
		if (!bits)
			return std::unexpected(bits.error());
		p.bits = std::move(*bits);
		p.seed = in.seed;
		p.anchors = in.anchors;
		std::vector<std::optional<double>> angle(c.count(1));
		for (auto [e, a] : in.bends)
		{
			if (e >= angle.size() || angle[e] || !std::isfinite(a) || c.cell(1, e).cofaces.size() != 2)
				return spin_error(SpinError::constraint, 1, e);
			angle[e] = a;
		}
		for (Id e = 0; e < c.count(1); ++e)
		{
			auto& f = c.cell(1, e).cofaces;
			double w = m.weights[e];
			if (in.weights == PairWeights::positive)
			{
				w = 0;
				for (auto a : f)
					w += m.faces[a.id].area / lengths[e] / lengths[e] / 3;
			}
			if (!(w > 0) || !std::isfinite(w) || !std::isfinite(1 / w))
				return spin_error(SpinError::weights, 1, e);
			p.weights.push_back(w);
			if (f.size() == 2)
			{
				auto i = f[0].id, j = f[1].id;
				auto z = tangent_quat(m.direction(c, j, e).value()), t = complex_quat(p.spin.tau[e]);
				if (angle[e])
				{
					auto a = .5 * *angle[e];
					t = (identity_spin() * std::cos(a) + z * std::sin(a)) * t;
				}
				p.pairs.push_back({e, i, j, t, z, 1 / w, angle[e].has_value()});
			}
		}
		auto proj = Reconstruction::prepare(c, p.weights, in.anchors, in.embedding);
		if (!proj)
			return std::unexpected(proj.error());
		p.projection = std::move(*proj);
		std::vector<std::optional<Vec>> pins(c.count(0));
		for (auto a : p.anchors)
			pins[a.vertex] = a.position;
		for (Id e = 0; e < c.count(1); ++e)
		{
			auto [i, j] = c.edge(e);
			if (pins[i] && pins[j] && std::abs(linalg::length(*pins[i] - *pins[j]) / lengths[e] - 1) > 1e-8)
				return spin_error(SpinError::constraint, 1, e);
		}
		auto report = inspect(c);
		std::vector<bool> seen(report.components);
		for (Id i = 0; i < c.count(2); ++i)
		{
			auto part = report.vertex_component[c.face(i)[0]];
			if (!seen[part])
				p.roots.push_back(i);
			seen[part] = true;
		}
		if (!in.embedding.empty())
		{
			auto init = fit_frames(c, m, in.embedding);
			if (!init)
				return std::unexpected(init.error());
			p.initial = std::move(*init);
		}
		else if (!in.field.empty())
		{
			if (in.field.size() != c.count(2))
				return spin_error(SpinError::size);
			p.initial = in.field;
			for (Id i = 0; i < p.initial.size(); ++i)
				if (!(std::abs(length(p.initial[i]) - 1) < 1e-10))
					return spin_error(SpinError::invalid, 2, i);
		}
		else
		{
			std::mt19937 rng{in.seed};
			auto draw = [&]()
			{
				return 2. * static_cast<double>(rng()) / rng.max() - 1;
			};
			for (Id i = 0; i < c.count(2); ++i)
				p.initial.push_back(unit(Quaternion{draw(), draw(), draw(), draw()}));
		}
		return p;
	}
} // namespace almond::math::discrete
