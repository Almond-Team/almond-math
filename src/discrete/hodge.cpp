#include "almond/math/discrete/hodge.hpp"
namespace almond::math::discrete
{
	sp::Result<Hodge> Hodge::prepare(const Complex& c, Positions vertices, const Relative& rel)
	{
		if (!rel.compatible(c))
			return std::unexpected(sp::Error::stale);
		Hodge h;
		h.revision_ = c.revision();
		h.dimension_ = c.dimension();
		for (Id k = 0; k <= c.dimension(); ++k)
		{
			auto m = whitney::mass(c, vertices, k);
			if (!m)
				return std::unexpected(m.error());
			auto& excluded = h.excluded_[k];
			excluded.resize(c.count(k));
			sp::Constraints pins;
			for (Id i = 0; i < c.count(k); ++i)
				if (rel.excluded(k, i))
				{
					excluded[i] = true;
					pins.fixed.push_back(i);
				}
			sp::Triplets entries;
			m->each(
				[&](Id i, Id j, double v)
				{
					if (!excluded[i] && !excluded[j])
						entries.push_back({i, j, v});
				});
			h.mass_[k] = sp::Matrix::assemble(c.count(k), c.count(k), entries).value();
			auto r = h.factors_[k].prepare(h.mass_[k], {}, pins);
			if (!r)
				return std::unexpected(r.error());
			if (k < c.dimension())
				h.d_[k] = incidence(c, k, Side::primal, rel).value();
		}
		return h;
	}
	bool Hodge::admissible(Id k, sp::Input x) const
	{
		if (k > dimension_ || x.size() != mass_[k].rows())
			return false;
		for (Id i = 0; i < x.size(); ++i)
			if (!std::isfinite(x[i]) || (excluded_[k][i] && x[i] != 0))
				return false;
		return true;
	}
	sp::Result<sp::Vector> Hodge::delta(Id k, sp::Input x) const
	{
		if (!k || !admissible(k, x))
			return std::unexpected(sp::Error::invalid);
		auto v = mass_[k].apply(x);
		if (!v)
			return std::unexpected(v.error());
		auto rhs = d_[k - 1].apply(*v, 1, true);
		if (!rhs)
			return std::unexpected(rhs.error());
		auto& p = factors_[k - 1];
		auto r = p.solve(*rhs, sp::Vector(p.constraints().fixed.size()));
		if (!r)
			return std::unexpected(r.error());
		if (!r->converged)
			return std::unexpected(sp::Error::iteration_limit);
		return std::move(r->x);
	}
	sp::Result<Degrees> Hodge::dirac(const Degrees& x) const
	{
		Degrees y;
		for (Id k = 0; k <= dimension_; ++k)
		{
			if (!admissible(k, x[k]))
				return std::unexpected(sp::Error::invalid);
			y[k].resize(x[k].size());
		}
		for (Id k = 0; k < dimension_; ++k)
		{
			auto a = d_[k].apply(x[k]);
			if (!a)
				return std::unexpected(a.error());
			auto b = delta(k + 1, x[k + 1]);
			if (!b)
				return std::unexpected(b.error());
			for (Id j = 0; j < a->size(); ++j)
				y[k + 1][j] += (*a)[j];
			for (Id j = 0; j < b->size(); ++j)
				y[k][j] += (*b)[j];
		}
		return y;
	}
	sp::Result<sp::Vector> Hodge::laplacian(Id k, sp::Input v) const
	{
		if (!admissible(k, v))
			return std::unexpected(sp::Error::invalid);
		Degrees x;
		for (Id i = 0; i <= dimension_; ++i)
			x[i].resize(mass_[i].rows());
		std::ranges::copy(v, x[k].begin());
		auto first = dirac(x);
		if (!first)
			return std::unexpected(first.error());
		auto r = dirac(*first);
		if (!r)
			return std::unexpected(r.error());
		return std::move((*r)[k]);
	}
	sp::Result<Decomposition> Hodge::decompose(const Complex& c, Id k, sp::Input v,
	                                           std::span<const topology::Chain> cycles, double tol) const
	{
		if (c.revision() != revision_)
			return std::unexpected(sp::Error::stale);
		if (!admissible(k, v) || !std::isfinite(tol) || tol <= 0)
			return std::unexpected(sp::Error::invalid);
		Decomposition r;
		auto& m = mass_[k];
		auto inner = [&](sp::Input a, sp::Input b)
		{
			return sp::dot(a, m.apply(b).value());
		};
		auto n = v.size();
		r.harmonic.assign(v.begin(), v.end());
		r.harmonic_dimension = static_cast<Id>(std::ranges::count(excluded_[k], false));
		auto project = [&](sp::Vector& out, Id source, bool coexact) -> sp::Result<void>
		{
			out.resize(n);
			if (source > dimension_)
				return {};
			std::vector<sp::Vector> basis;
			sp::Vector unit(c.count(source));
			for (Id j = 0; j < unit.size(); ++j)
				if (!excluded_[source][j])
				{
					unit[j] = 1;
					auto candidate = coexact ? delta(source, unit) : d_[source].apply(unit);
					unit[j] = 0;
					if (!candidate)
						return std::unexpected(candidate.error());
					auto& u = *candidate;
					double original = inner(u, u);
					for (int pass = 0; pass < 2; ++pass)
						for (auto& b : basis)
						{
							double a = inner(b, u);
							for (Id i = 0; i < n; ++i)
								u[i] -= a * b[i];
						}
					auto squared = inner(u, u);
					if (squared <= tol * tol * original)
						continue;
					auto norm = std::sqrt(squared);
					for (auto& a : u)
						a /= norm;
					double alpha = inner(u, v);
					for (Id i = 0; i < n; ++i)
					{
						out[i] += alpha * u[i];
						r.harmonic[i] -= alpha * u[i];
					}
					if (!r.harmonic_dimension)
						return std::unexpected(sp::Error::rank);
					--r.harmonic_dimension;
					basis.push_back(std::move(u));
				}
			return {};
		};
		auto exact = project(r.exact, k ? k - 1 : 4, false);
		if (!exact)
			return std::unexpected(exact.error());
		auto coexact = project(r.coexact, k + 1, true);
		if (!coexact)
			return std::unexpected(coexact.error());
		if (k < dimension_)
			r.closed = sp::norm(d_[k].apply(r.harmonic).value());
		if (k)
		{
			auto adjoint = delta(k, r.harmonic);
			if (!adjoint)
				return std::unexpected(adjoint.error());
			r.coclosed = sp::norm(*adjoint);
		}
		r.orthogonality = std::max({std::abs(inner(r.exact, r.coexact)), std::abs(inner(r.exact, r.harmonic)),
		                            std::abs(inner(r.harmonic, r.coexact))});
		for (Id i = 0; i < n; ++i)
			r.reconstruction = std::hypot(r.reconstruction, v[i] - r.exact[i] - r.coexact[i] - r.harmonic[i]);
		for (auto& cycle : cycles)
		{
			if (cycle.size() != n)
				return std::unexpected(sp::Error::size);
			auto b = topology::boundary(c, k, cycle);
			if (!b)
				return std::unexpected(sp::Error::invalid);
			for (Id i = 0; i < b->size(); ++i)
				if ((*b)[i] && !excluded_[k - 1][i])
					return std::unexpected(sp::Error::invalid);
			double period = 0;
			for (Id i = 0; i < n; ++i)
				period += r.harmonic[i] * static_cast<double>(cycle[i]);
			r.periods.push_back(period);
		}
		return r;
	}
} // namespace almond::math::discrete
