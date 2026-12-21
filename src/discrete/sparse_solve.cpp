#include <atomic>

#include "almond/math/linalg/sparse/solve.hpp"
namespace almond::math::linalg::sparse
{
	namespace
	{
		auto ticket()
		{
			static std::atomic<std::uint64_t> next{};
			return ++next;
		}
		bool finite(Input x)
		{
			return std::ranges::all_of(x,
			                           [](double a)
			                           {
										   return std::isfinite(a);
									   });
		}
		bool same_layout(const Constraints& a, const Constraints& b)
		{
			return a.fixed == b.fixed && a.equations.same_pattern(b.equations) && a.kernel.size() == b.kernel.size();
		}
	} // namespace
	Result<void> Plan::analyze(const Matrix& a, Options opt, const Constraints& c)
	{
		if (analyzed_ && options_ == opt && original_.same_pattern(a) && same_layout(constraints_, c))
		{
			if (original_ != a || constraints_ != c)
				ready_ = false;
			return {};
		}
		ready_ = analyzed_ = false;
		auto n = a.cols();
		if (!(opt.rank_tolerance >= 0 && opt.tolerance > 0) || !std::isfinite(opt.rank_tolerance + opt.tolerance))
			return std::unexpected(Error::invalid);
		if (a.rows() < n || (a.rows() != n && opt.method != Method::qr) ||
		    (c.equations.rows() && c.equations.cols() != n))
			return std::unexpected(Error::size);
		if (opt.method == Method::qr && (!c.fixed.empty() || c.equations.rows() || !c.kernel.empty()))
			return std::unexpected(Error::invalid);
		if ((c.equations.rows() || !c.kernel.empty()) && opt.method != Method::indefinite && opt.method != Method::lu)
			return std::unexpected(Error::invalid);
		original_ = a;
		constraints_ = c;
		options_ = opt;
		fixed_.assign(n, c.fixed.size());
		local_.assign(n, n);
		free_.clear();
		for (Index j = 0; j < c.fixed.size(); ++j)
		{
			auto i = c.fixed[j];
			if (i >= n)
				return std::unexpected(Error::index);
			if (fixed_[i] != c.fixed.size())
				return std::unexpected(Error::conflict);
			fixed_[i] = j;
		}
		for (Index i = 0; i < n; ++i)
			if (fixed_[i] == c.fixed.size())
			{
				local_[i] = free_.size();
				free_.push_back(i);
			}
		++counters_.analyses;
		analyzed_ = true;
		return {};
	}
	Result<void> Plan::factor(const Matrix& a, const Constraints& c)
	{
		if (!analyzed_ || !original_.same_pattern(a) || !same_layout(c, constraints_))
		{
			ready_ = false;
			return std::unexpected(Error::stale);
		}
		if (ready_ && original_ == a && constraints_ == c)
			return {};
		ready_ = false;
		auto n = a.cols(), u = free_.size(), l = c.equations.rows(), size = u + l + c.kernel.size();
		if (size < u || size < l)
			return std::unexpected(Error::overflow);
		if (options_.method == Method::qr)
			reduced_ = a;
		else
		{
			Triplets t;
			t.reserve(a.nnz());
			a.each(
				[&](Index i, Index j, double v)
				{
					if (local_[i] < n && local_[j] < n)
						t.push_back({local_[i], local_[j], v});
				});
			auto condition = [&](Index row, Index j, double v)
			{
				if (local_[j] < n && v != 0)
				{
					t.push_back({u + row, local_[j], v});
					t.push_back({local_[j], u + row, v});
				}
			};
			c.equations.each(condition);
			for (Index k = 0; k < c.kernel.size(); ++k)
			{
				auto& mode = c.kernel[k];
				if (mode.size() != n || !finite(mode) || norm(mode) == 0)
					return std::unexpected(Error::invalid);
				auto am = a.apply(mode);
				if (!am || norm(*am) > options_.tolerance * norm(a.view().values) * norm(mode))
					return std::unexpected(Error::invalid);
				for (Index i = 0; i < n; ++i)
					condition(l + k, i, mode[i]);
			}
			auto red = Matrix::assemble(size, size, t, Storage::csr, Zeros::keep);
			if (!red)
				return std::unexpected(red.error());
			reduced_ = std::move(*red);
		}
		factors_ = {};
		auto result = factors_.factor(reduced_, options_);
		if (!result)
			return result;
		original_ = a;
		constraints_ = c;
		revision_ = ticket();
		ready_ = true;
		++counters_.factorizations;
		counters_.nonzeros = a.nnz();
		auto& f = factors_;
		Index stored = f.diagonal.size();
		for (auto& row : f.rows)
			stored += row.size();
		counters_.factor_entries = stored;
		counters_.storage_bytes =
			a.bytes() + reduced_.bytes() + c.equations.bytes() +
			(local_.capacity() + free_.capacity() + fixed_.capacity() + f.pivots.capacity()) * sizeof(Index) +
			stored * (sizeof(Index) + sizeof(double)) + f.rotations.capacity() * sizeof(factors::Rotation);
		return {};
	}
	Result<void> Plan::prepare(const Matrix& a, Options opt, const Constraints& c)
	{
		auto r = analyze(a, opt, c);
		if (!r)
			return r;
		return factor(a, c);
	}
	Result<Solution> Plan::solve(Input b, Workspace& w, Input prescribed, Input targets, bool transpose) const
	{
		if (!ready_)
			return std::unexpected(Error::stale);
		const auto& c = constraints_;
		auto n = original_.cols(), u = free_.size();
		bool qr = options_.method == Method::qr;
		if (transpose && qr)
			return std::unexpected(Error::invalid);
		if (b.size() != original_.rows() || prescribed.size() != c.fixed.size() || targets.size() != c.equations.rows())
			return std::unexpected(Error::size);
		if (!finite(b) || !finite(prescribed) || !finite(targets))
			return std::unexpected(Error::non_finite);
		for (auto& z : c.kernel)
			if (std::abs(dot(z, b)) > options_.tolerance * norm(z) * norm(b))
				return std::unexpected(Error::conflict);
		Solution s;
		s.method = options_.method;
		s.revision = revision_;
		Vector rhs(reduced_.rows());
		s.x.resize(n);
		if (qr)
			std::ranges::copy(b, rhs.begin());
		else
		{
			for (Index i = 0; i < u; ++i)
				rhs[i] = b[free_[i]];
			for (Index j = 0; j < c.fixed.size(); ++j)
				s.x[c.fixed[j]] = prescribed[j];
			if (!prescribed.empty())
				original_.each(
					[&](Index i, Index j, double a)
					{
						if (transpose)
							std::swap(i, j);
						if (local_[i] < n && local_[j] == n)
							rhs[local_[i]] -= a * s.x[j];
					});
			std::ranges::copy(targets, rhs.begin() + static_cast<std::ptrdiff_t>(u));
			c.equations.each(
				[&](Index i, Index j, double v)
				{
					if (local_[j] == n)
						rhs[u + i] -= v * s.x[j];
				});
			for (Index k = 0; k < c.kernel.size(); ++k)
				rhs[u + targets.size() + k] = -dot(c.kernel[k], s.x);
		}
		if (!finite(rhs))
			return std::unexpected(Error::non_finite);
		w.rhs = rhs;
		++w.counters.solves;
		if (s.method == Method::cg || s.method == Method::pcg)
		{
			auto it = factors_.iterate(reduced_, options_, w);
			if (!it)
				return std::unexpected(it.error());
			s.iterations = *it;
		}
		else
			factors_.substitute(w.rhs, s.method, transpose);
		if (!finite(w.rhs))
			return std::unexpected(Error::non_finite);
		for (Index i = 0; i < u; ++i)
			s.x[free_[i]] = w.rhs[i];
		s.multipliers.assign(w.rhs.begin() + static_cast<std::ptrdiff_t>(u), w.rhs.end());
		auto ax = reduced_.apply(w.rhs, 1, transpose);
		if (!ax)
			return std::unexpected(ax.error());
		++w.counters.applications;
		for (Index i = 0; i < rhs.size(); ++i)
			(*ax)[i] -= rhs[i];
		auto equations = qr ? rhs.size() : u;
		s.residual = norm(Input{*ax}.first(equations));
		s.violation = norm(Input{*ax}.subspan(equations));
		auto scale = norm(rhs) + norm(reduced_.view().values) * norm(w.rhs);
		s.relative = scale != 0 ? norm(*ax) / scale : norm(*ax);
		if (qr)
		{
			auto normal = reduced_.apply(*ax, 1, true);
			if (!normal)
				return std::unexpected(normal.error());
			++w.counters.applications;
			s.stationarity = norm(*normal);
			s.converged = s.stationarity <= options_.tolerance * norm(reduced_.view().values) * scale;
		}
		else
			s.converged = s.relative <= options_.tolerance;
		if (!c.fixed.empty())
		{
			auto force = original_.apply(s.x, 1, transpose);
			if (!force)
				return std::unexpected(force.error());
			++w.counters.applications;
			c.equations.each(
				[&](Index i, Index j, double v)
				{
					(*force)[j] += v * s.multipliers[i];
				});
			for (Index k = 0; k < c.kernel.size(); ++k)
				for (Index j = 0; j < n; ++j)
					(*force)[j] += c.kernel[k][j] * s.multipliers[targets.size() + k];
			for (auto i : c.fixed)
				s.reactions.push_back((*force)[i] - b[i]);
		}
		return s;
	}
	Result<Solution> solve(const Matrix& a, Input b, Options opt)
	{
		Plan plan;
		auto r = plan.prepare(a, opt);
		if (!r)
			return std::unexpected(r.error());
		return plan.solve(b);
	}
	Result<Solution> solve_with(Provider provider, const Matrix& a, Input b, Options opt)
	{
		if (!provider)
			return std::unexpected(Error::unavailable);
		return provider(a, b, opt);
	}
} // namespace almond::math::linalg::sparse
