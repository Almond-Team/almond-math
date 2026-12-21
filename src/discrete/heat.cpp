#include "almond/math/discrete/heat.hpp"
namespace almond::math::discrete
{
	sp::Result<HeatPlan> HeatPlan::prepare(const Complex& c, Positions x, const HeatOptions& opt)
	{
		if (!(opt.time > 0) || !(opt.poisson_shift >= 0) || !std::isfinite(opt.time + opt.poisson_shift))
			return std::unexpected(sp::Error::invalid);
		auto report = inspect(c);
		if (!report.valid() || !report.components)
			return std::unexpected(sp::Error::invalid);
		auto h = triangle_stars(c, x);
		if (!h)
			return std::unexpected(h.error());
		auto stiffness = h->stiffness(c);
		if (!stiffness)
			return std::unexpected(stiffness.error());
		auto& k = *stiffness;
		HeatPlan p;
		p.revision_ = c.revision();
		p.component_ = report.vertex_component;
		p.options_ = opt;
		auto& mass = opt.diagonal_mass.empty() ? h->weights[0] : opt.diagonal_mass;
		if (mass.size() != x.size() || !std::ranges::all_of(mass,
		                                                    [](double a)
		                                                    {
																return std::isfinite(a) && a > 0;
															}))
			return std::unexpected(sp::Error::invalid);
		p.times_.assign(report.components, opt.time);
		if (opt.rule == TimeRule::mean_edge_squared)
		{
			sp::Vector sums(report.components);
			std::vector<Id> counts(report.components);
			for (Id e = 0; e < c.count(1); ++e)
			{
				auto [a, b] = c.edge(e);
				auto j = p.component_[a];
				sums[j] += linalg::length(x[a] - x[b]);
				++counts[j];
			}
			for (Id j = 0; j < sums.size(); ++j)
			{
				double mean = sums[j] / static_cast<double>(counts[j]);
				p.times_[j] *= mean * mean;
			}
		}
		sp::Triplets entries;
		k.each(
			[&](Id i, Id j, double v)
			{
				entries.push_back({i, j, p.times_[p.component_[i]] * v});
			});
		for (Id i = 0; i < x.size(); ++i)
			entries.push_back({i, i, mass[i]});
		auto heat = sp::Matrix::assemble(x.size(), x.size(), entries);
		if (!heat)
			return std::unexpected(heat.error());
		if (opt.boundary != HeatBoundary::zero)
		{
			auto r = p.free_.prepare(*heat);
			if (!r)
				return std::unexpected(r.error());
		}
		if (opt.boundary != HeatBoundary::insulated)
		{
			sp::Constraints pins;
			for (auto& loop : report.loops)
				pins.fixed.insert(pins.fixed.end(), loop.begin(), loop.end());
			auto r = p.zero_.prepare(*heat, {}, pins);
			if (!r)
				return std::unexpected(r.error());
		}
		sp::Constraints anchors;
		if (opt.poisson_shift > 0)
		{
			auto shift = sp::Matrix::diagonal(sp::Vector(x.size(), opt.poisson_shift));
			auto a = sp::combine(k, 1, *shift, 1);
			if (!a)
				return std::unexpected(a.error());
			k = std::move(*a);
		}
		else
		{
			std::vector<bool> seen(report.components);
			for (Id i = 0; i < x.size(); ++i)
				if (!seen[p.component_[i]])
				{
					anchors.fixed.push_back(i);
					seen[p.component_[i]] = true;
				}
		}
		auto r = p.poisson_.prepare(k, {}, anchors);
		if (!r)
			return std::unexpected(r.error());
		for (Id i = 0; i < c.count(2); ++i)
			p.elements_.push_back(element<2>(c, x, i).value());
		return p;
	}
	sp::Result<Distance> HeatPlan::distance(const Complex& c, std::span<const Source> sources) const
	{
		if (revision_ != c.revision())
			return std::unexpected(sp::Error::stale);
		if (sources.empty() || !std::ranges::all_of(sources,
		                                            [](auto& s)
		                                            {
														return s.weight > 0;
													}))
			return std::unexpected(sp::Error::invalid);
		auto b = weak_load(c, sources);
		if (!b)
			return std::unexpected(b.error());
		Distance r;
		auto n = c.count(0);
		r.heat.resize(n);
		for (auto* solver : {&free_, &zero_})
			if (solver->ready())
			{
				auto s = solver->solve(*b, sp::Vector(solver->constraints().fixed.size()));
				if (!s)
					return std::unexpected(s.error());
				if (!s->converged)
					return std::unexpected(sp::Error::iteration_limit);
				r.heat_residual = std::max(r.heat_residual, s->residual);
				r.heat_relative = std::max(r.heat_relative, s->relative);
				for (Id i = 0; i < n; ++i)
					r.heat[i] += s->x[i] * (options_.boundary == HeatBoundary::average ? .5 : 1.);
			}
		sp::Vector rhs(n);
		for (Id i = 0; i < c.count(2); ++i)
		{
			auto v = c.face(i);
			auto& p = elements_[i];
			auto g = p.gradient({0, r.heat[v[1]] - r.heat[v[0]], r.heat[v[2]] - r.heat[v[0]]});
			double scale = std::max({std::abs(g[0]), std::abs(g[1]), std::abs(g[2])});
			r.zero_gradient.push_back(scale == 0);
			if (scale != 0)
			{
				for (Id j = 0; j < 3; ++j)
					g[j] /= scale;
				g = g * (-1 / linalg::length(g));
			}
			r.directions.push_back(g);
			for (Id j = 0; j < 3; ++j)
				rhs[v[j]] += p.measure * linalg::dot(p.gradients[j], g);
		}
		auto solution = poisson_.solve(rhs, sp::Vector(poisson_.constraints().fixed.size()));
		if (!solution)
			return std::unexpected(solution.error());
		if (!solution->converged)
			return std::unexpected(sp::Error::iteration_limit);
		r.poisson_relative = solution->relative;
		r.poisson_residual = solution->residual;
		r.values = std::move(solution->x);
		sp::Vector minimum(times_.size(), std::numeric_limits<double>::infinity());
		for (auto& source : sources)
		{
			auto j = component_[source.vertex_id(c, 0)];
			minimum[j] = std::min(minimum[j], source.sample(c, r.values));
		}
		for (Id i = 0; i < n; ++i)
		{
			auto a = minimum[component_[i]];
			r.available.push_back(std::isfinite(a));
			if (r.available.back())
				r.values[i] -= a;
			else
				r.values[i] = std::numeric_limits<double>::quiet_NaN();
		}
		return r;
	}
} // namespace almond::math::discrete
