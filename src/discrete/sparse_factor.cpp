#include "almond/math/linalg/sparse/solve.hpp"

namespace almond::math::linalg::sparse::factors
{
	namespace
	{
		double get(const Numeric::Row& r, Index k)
		{
			auto it = r.find(k);
			return it == r.end() ? 0 : it->second;
		}
		void axpy(Numeric::Row& r, const Numeric::Row& v, double s, Index first)
		{
			for (auto it = v.lower_bound(first); it != v.end(); ++it)
			{
				auto& x = r[it->first];
				x += s * it->second;
				if (x == 0)
					r.erase(it->first);
			}
		}
	} // namespace
	Result<void> Numeric::factor(const Matrix& a, Options opt)
	{
		auto m = a.rows(), n = a.cols();
		bool iterative = opt.method == Method::cg || opt.method == Method::pcg;
		bool spd = iterative || opt.method == Method::cholesky;
		if (m < n || (m != n && opt.method != Method::qr))
			return std::unexpected(Error::size);
		double scale = 0;
		for (double v : a.view().values)
			scale = std::max(scale, std::abs(v));
		double threshold = opt.rank_tolerance * scale;
		if (spd || opt.method == Method::indefinite)
		{
			bool symmetric = true;
			a.each(
				[&](Index i, Index j, double v)
				{
					if (std::abs(a.at(j, i) - v) > threshold)
						symmetric = false;
				});
			if (!symmetric)
				return std::unexpected(Error::not_symmetric);
		}
		diagonal.resize(n);
		if (iterative)
		{
			for (Index i = 0; i < n; ++i)
			{
				auto d = a.at(i, i);
				if (!(d > threshold))
					return std::unexpected(Error::not_spd);
				diagonal[i] = opt.method == Method::cg ? 1 : 1 / d;
			}
			return {};
		}
		rows.resize(m);
		a.each(
			[&](Index i, Index j, double v)
			{
				if (v != 0 && (!spd || i <= j))
					rows[i][j] = v;
			});
		for (Index k = 0; k < n; ++k)
		{
			if (spd)
			{
				// Store only U for A = U^T U. Fill is inserted into the active row maps.
				auto d = get(rows[k], k);
				if (!(d > threshold))
					return std::unexpected(Error::not_spd);
				diagonal[k] = std::sqrt(d);
				rows[k].erase(k);
				for (auto& it : rows[k])
					it.second /= diagonal[k];
				for (auto [i, v] : rows[k])
					axpy(rows[i], rows[k], -v, i);
				continue;
			}
			if (opt.method == Method::qr)
			{
				for (Index i = k + 1; i < m; ++i)
				{
					auto b = get(rows[i], k);
					if (b == 0)
						continue;
					auto x = get(rows[k], k), r = std::hypot(x, b), cs = x / r, sn = b / r;
					rotations.push_back({k, i, cs, sn});
					Row upper, lower;
					axpy(upper, rows[k], cs, k);
					axpy(upper, rows[i], sn, k);
					axpy(lower, rows[k], -sn, k + 1);
					axpy(lower, rows[i], cs, k + 1);
					rows[k].swap(upper);
					rows[i].swap(lower);
				}
			}
			else
			{
				Index pivot = k;
				for (Index i = k + 1; i < m; ++i)
					if (std::abs(get(rows[i], k)) > std::abs(get(rows[pivot], k)))
						pivot = i;
				pivots.push_back(pivot);
				rows[k].swap(rows[pivot]);
			}
			auto d = get(rows[k], k);
			if (!(std::abs(d) > threshold))
				return std::unexpected(Error::rank);
			diagonal[k] = d;
			rows[k].erase(k);
			if (opt.method != Method::qr)
				for (Index i = k + 1; i < m; ++i)
				{
					auto v = get(rows[i], k);
					if (v == 0)
						continue;
					rows[i][k] = v / d;
					axpy(rows[i], rows[k], -v / d, k + 1);
				}
		}
		for (auto d : diagonal)
			if (!std::isfinite(d))
				return std::unexpected(Error::non_finite);
		return {};
	}
	void Numeric::substitute(Vector& x, Method method, bool transposed) const
	{
		Index n = diagonal.size();
		auto upper_t = [&]()
		{
			for (Index i = 0; i < n; ++i)
			{
				x[i] /= diagonal[i];
				for (auto [j, w] : rows[i])
					if (j > i)
						x[j] -= w * x[i];
			}
		};
		if (method == Method::cholesky)
			upper_t();
		else if (method == Method::qr)
		{
			for (auto [i, j, c, s] : rotations)
			{
				double tmp = c * x[i] + s * x[j];
				x[j] = -s * x[i] + c * x[j];
				x[i] = tmp;
			}
			x.resize(n);
		}
		else if (transposed)
		{
			upper_t();
			for (Index i = n; i-- > 0;)
				for (auto [j, v] : rows[i])
					if (j < i)
						x[j] -= v * x[i];
			for (Index i = n; i-- > 0;)
				std::swap(x[i], x[pivots[i]]);
			return;
		}
		else
		{
			for (Index i = 0; i < n; ++i)
				std::swap(x[i], x[pivots[i]]);
			for (Index i = 0; i < n; ++i)
				for (auto [j, v] : rows[i])
					if (j < i)
						x[i] -= v * x[j];
		}
		for (Index i = n; i-- > 0;)
		{
			for (auto [j, v] : rows[i])
				if (j > i)
					x[i] -= v * x[j];
			x[i] /= diagonal[i];
		}
	}
	Result<Index> Numeric::iterate(const Matrix& a, Options opt, Workspace& w) const
	{
		auto n = a.rows();
		auto& x = w.rhs;
		auto& r = w.r;
		auto& p = w.p;
		auto& z = w.z;
		auto& ax = w.ax;
		r = x;
		Vector original = x;
		x.assign(n, 0);
		p.resize(n);
		z.resize(n);
		ax.resize(n);
		auto apply = [&](Input v)
		{
			++w.counters.applications;
			std::ranges::fill(ax, 0.);
			a.each(
				[&](Index i, Index j, double q)
				{
					ax[i] += q * v[j];
				});
		};
		auto precondition = [&]()
		{
			for (Index i = 0; i < n; ++i)
				z[i] = r[i] * diagonal[i];
			return dot(z, r);
		};
		double bnorm = norm(r), anorm = norm(a.view().values);
		if (bnorm == 0)
			return 0;
		double rz = precondition();
		p = z;
		for (Index step = 0; step < opt.max_iterations; ++step)
		{
			apply(p);
			auto pap = dot(p, ax);
			if (!(pap > 0))
				return std::unexpected(Error::not_spd);
			auto alpha = rz / pap;
			for (Index i = 0; i < n; ++i)
			{
				x[i] += alpha * p[i];
				r[i] -= alpha * ax[i];
			}
			auto target = opt.tolerance * (anorm * norm(x) + bnorm);
			if (norm(r) <= target)
			{
				apply(x);
				for (Index i = 0; i < n; ++i)
					r[i] = original[i] - ax[i];
				if (norm(r) <= target)
					return step + 1;
				rz = precondition();
				p = z;
				continue;
			}
			auto next = precondition();
			for (Index i = 0; i < n; ++i)
				p[i] = z[i] + (next / rz) * p[i];
			rz = next;
		}
		return std::unexpected(Error::iteration_limit);
	}
} // namespace almond::math::linalg::sparse::factors
