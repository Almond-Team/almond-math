#include "almond/math/discrete/poisson.hpp"
namespace almond::math::discrete
{
	double Source::sample(const Complex& c, sp::Input x) const
	{
		double sum = 0;
		for (Id i = 0; i <= degree; ++i)
			sum += x[vertex_id(c, i)] * barycentric[i];
		return sum;
	}
	sp::Result<sp::Vector> weak_load(const Complex& c, std::span<const Source> sources)
	{
		sp::Vector b(c.count(0));
		for (auto& s : sources)
		{
			if ((s.degree != 0 && s.degree != 2) || s.id >= c.count(s.degree) || !std::isfinite(s.weight))
				return std::unexpected(sp::Error::invalid);
			double total = 0;
			for (Id i = 0; i <= s.degree; ++i)
			{
				auto w = s.barycentric[i];
				if (!std::isfinite(w) || w < -1e-13)
					return std::unexpected(sp::Error::invalid);
				total += w;
				auto& value = b[s.vertex_id(c, i)];
				value += s.weight * w;
				if (!std::isfinite(value))
					return std::unexpected(sp::Error::non_finite);
			}
			if (std::abs(total - 1) > 1e-12)
				return std::unexpected(sp::Error::invalid);
		}
		return b;
	}
	sp::Result<sp::Vector> density(const sp::Matrix& mass, sp::Input b)
	{
		auto r = sp::solve(mass, b);
		if (!r)
			return std::unexpected(r.error());
		if (!r->converged)
			return std::unexpected(sp::Error::iteration_limit);
		return std::move(r->x);
	}
	sp::Result<sp::Vector> neumann_load(const Complex& c, Positions x, std::span<const Flux> data)
	{
		if (x.size() != c.count(0) || c.dimension() != 2)
			return std::unexpected(sp::Error::size);
		sp::Vector b(x.size());
		for (auto [e, q] : data)
		{
			if (e >= c.count(1) || c.cell(1, e).cofaces.size() != 1 || !std::isfinite(q))
				return std::unexpected(sp::Error::invalid);
			auto [i, j] = c.edge(e);
			double v = q * linalg::length(x[i] - x[j]) * .5;
			if (!std::isfinite(v))
				return std::unexpected(sp::Error::non_finite);
			b[i] += v;
			b[j] += v;
		}
		return b;
	}
	sp::Result<Poisson> Poisson::prepare(const Complex& c, const sp::Matrix& k, sp::Input mass,
	                                     std::span<const Id> pins, Gauge gauge, std::span<const Id> anchors)
	{
		auto report = inspect(c);
		if (!report.valid() || k.rows() != c.count(0) || k.cols() != k.rows() || mass.size() != k.rows())
			return std::unexpected(sp::Error::size);
		Poisson p;
		p.components_ = std::move(report.vertex_component);
		p.revision_ = c.revision();
		p.gauge_ = gauge;
		p.mass_.assign(mass.begin(), mass.end());
		p.totals_.resize(report.components);
		p.fixed_.resize(report.components);
		p.anchors_.resize(report.components, k.rows());
		sp::Constraints condition;
		for (Id i = 0; i < mass.size(); ++i)
		{
			if (!(mass[i] > 0) || !std::isfinite(mass[i]))
				return std::unexpected(sp::Error::invalid);
			auto j = p.components_[i];
			p.totals_[j] += mass[i];
			p.anchors_[j] = std::min(p.anchors_[j], i);
		}
		for (Id i : pins)
		{
			if (i >= k.rows())
				return std::unexpected(sp::Error::index);
			p.fixed_[p.components_[i]] = true;
			condition.fixed.push_back(i);
		}
		p.prescribed_ = pins.size();
		std::vector<bool> anchored(report.components);
		for (Id i : anchors)
		{
			if (i >= k.rows())
				return std::unexpected(sp::Error::index);
			auto j = p.components_[i];
			if (anchored[j] || p.fixed_[j])
				return std::unexpected(sp::Error::conflict);
			p.anchors_[j] = i;
			anchored[j] = true;
		}
		for (Id j = 0; j < report.components; ++j)
			if (!p.fixed_[j])
				condition.fixed.push_back(p.anchors_[j]);
		auto result = p.plan_.prepare(k, {}, condition);
		if (!result)
			return std::unexpected(result.error());
		return p;
	}
	std::expected<Potential, Incompatible> Poisson::solve(const Complex& c, sp::Input b, sp::Input values,
	                                                      Compatibility mode) const
	{
		if (revision_ != c.revision())
			return std::unexpected(Incompatible{sp::Error::stale, {}});
		if (b.size() != mass_.size() || values.size() != prescribed_)
			return std::unexpected(Incompatible{sp::Error::size, {}});
		sp::Vector sums(totals_.size()), scale(sums.size()), rhs(b.begin(), b.end()), correction(b.size());
		for (Id i = 0; i < b.size(); ++i)
		{
			auto j = components_[i];
			sums[j] += b[i];
			scale[j] += std::abs(b[i]);
		}
		Incompatible conflict{sp::Error::conflict, {}};
		for (Id j = 0; j < sums.size(); ++j)
			if (!fixed_[j] && std::abs(sums[j]) > 128 * std::numeric_limits<double>::epsilon() * scale[j])
				conflict.components.push_back(j);
		if (mode == Compatibility::reject && !conflict.components.empty())
			return std::unexpected(std::move(conflict));
		if (mode == Compatibility::project)
			for (Id i = 0; i < b.size(); ++i)
			{
				auto j = components_[i];
				if (!fixed_[j])
				{
					correction[i] = sums[j] * mass_[i] / totals_[j];
					rhs[i] -= correction[i];
				}
			}
		sp::Vector data(values.begin(), values.end());
		data.resize(plan_.constraints().fixed.size());
		auto r = plan_.solve(rhs, data);
		if (!r)
			return std::unexpected(Incompatible{r.error(), {}});
		if (gauge_ == Gauge::mass_mean)
		{
			sp::Vector mean(sums.size());
			for (Id i = 0; i < b.size(); ++i)
				mean[components_[i]] += r->x[i] * mass_[i];
			for (Id i = 0; i < b.size(); ++i)
			{
				auto j = components_[i];
				if (!fixed_[j])
					r->x[i] -= mean[j] / totals_[j];
			}
		}
		return Potential{std::move(*r), std::move(correction)};
	}
} // namespace almond::math::discrete
