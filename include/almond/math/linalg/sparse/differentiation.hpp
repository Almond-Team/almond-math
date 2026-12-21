#pragma once
#include "almond/math/linalg/sparse/solve.hpp"

namespace almond::math::linalg::sparse
{
	struct Adjoint
	{
		Vector rhs, entries, prescribed, targets;
	};
	/// Fixed active constraints. Coefficient variations follow the original triplet order.
	class Linearization
	{
		Vector x_;
		Triplets entries_;
		std::uint64_t revision_{};
		Linearization() = default;
		bool current(const Plan& p) const
		{
			return p.ready() && revision_ == p.revision();
		}

	public:
		static Result<Linearization> at(const Plan& p, const Solution& s, std::span<const Entry> source)
		{
			if (!p.ready() || s.revision != p.revision() || s.x.size() != p.matrix().cols() || !s.converged)
				return std::unexpected(Error::stale);
			if (p.method() == Method::qr || !p.constraints().kernel.empty())
				return std::unexpected(Error::unavailable);
			const auto& a = p.matrix();
			auto m = Matrix::assemble(a.rows(), a.cols(), source, a.view().storage, Zeros::keep);
			if (!m)
				return std::unexpected(m.error());
			if (*m != a && Matrix::assemble(a.rows(), a.cols(), source, a.view().storage).value() != a)
				return std::unexpected(Error::stale);
			Linearization l;
			l.revision_ = p.revision();
			l.x_ = s.x;
			l.entries_.assign(source.begin(), source.end());
			return l;
		}
		Result<Vector> jvp(const Plan& p, Input db, Input da, Input fixed = {}, Input targets = {}) const
		{
			if (!current(p))
				return std::unexpected(Error::stale);
			if (da.size() != entries_.size() || db.size() != x_.size())
				return std::unexpected(Error::size);
			Vector rhs(db.begin(), db.end());
			for (Index i = 0; i < da.size(); ++i)
			{
				auto& a = entries_[i];
				rhs[a.row] -= da[i] * x_[a.col];
			}
			auto s = p.solve(rhs, fixed, targets);
			if (!s)
				return std::unexpected(s.error());
			if (!s->converged)
				return std::unexpected(Error::iteration_limit);
			return std::move(s->x);
		}
		Result<Adjoint> vjp(const Plan& p, Input seed) const
		{
			if (!current(p))
				return std::unexpected(Error::stale);
			auto s =
				p.solve(seed, Vector(p.constraints().fixed.size()), Vector(p.constraints().equations.rows()), true);
			if (!s)
				return std::unexpected(s.error());
			if (!s->converged)
				return std::unexpected(Error::iteration_limit);
			Adjoint a{std::move(s->x), {}, std::move(s->reactions), std::move(s->multipliers)};
			for (auto& x : a.prescribed)
				x = -x;
			a.entries.reserve(entries_.size());
			for (auto& e : entries_)
				a.entries.push_back(-a.rhs[e.row] * x_[e.col]);
			return a;
		}
	};
} // namespace almond::math::linalg::sparse
