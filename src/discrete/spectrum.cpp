#include <numeric>
#include <random>

#include "almond/math/linalg/sparse/spectrum.hpp"
namespace almond::math::linalg::sparse
{
	namespace
	{
		void axpy(Vector& v, double s, Input b)
		{
			for (Index i = 0; i < v.size(); ++i)
				v[i] += s * b[i];
		}
		bool symmetric(const Matrix& m)
		{
			if (m.rows() != m.cols())
				return false;
			double tol = 128 * std::numeric_limits<double>::epsilon() * norm(m.view().values);
			bool ok = true;
			m.each(
				[&](Index i, Index j, double v)
				{
					if (std::abs(m.at(j, i) - v) > tol)
						ok = false;
				});
			return ok;
		}
	} // namespace
	Result<ritz::Rotation> ritz::symmetric(Basis a, double tolerance)
	{
		Index n = a.size();
		Basis q(n, Vector(n));
		double scale = 0;
		for (Index i = 0; i < n; ++i)
		{
			if (a[i].size() != n)
				return std::unexpected(Error::size);
			q[i][i] = 1;
			scale = std::max(scale, norm(a[i]));
		}
		for (Index sweep = 0; sweep < 80; ++sweep)
		{
			bool done = true;
			for (Index i = 0; i < n; ++i)
				for (Index j = i + 1; j < n; ++j)
				{
					double b = a[i][j];
					if (std::abs(b) <= tolerance * scale)
						continue;
					done = false;
					double tau = (a[j][j] - a[i][i]) / (2 * b);
					double t = std::copysign(1., tau) / (std::abs(tau) + std::hypot(1., tau));
					double c = 1 / std::hypot(1., t), s = c * t;
					a[i][i] -= t * b;
					a[j][j] += t * b;
					a[i][j] = a[j][i] = 0;
					for (Index k = 0; k < n; ++k)
					{
						if (k != i && k != j)
						{
							double u = a[i][k], v = a[j][k];
							a[i][k] = a[k][i] = c * u - s * v;
							a[j][k] = a[k][j] = s * u + c * v;
						}
						double u = q[i][k], v = q[j][k];
						q[i][k] = c * u - s * v;
						q[j][k] = s * u + c * v;
					}
				}
			if (done)
			{
				std::vector<Index> order(n);
				std::iota(order.begin(), order.end(), Index{});
				std::ranges::sort(order,
				                  [&](Index x, Index y)
				                  {
									  return a[x][x] < a[y][y];
								  });
				Rotation result;
				for (Index i : order)
				{
					result.values.push_back(a[i][i]);
					result.columns.push_back(std::move(q[i]));
				}
				return result;
			}
		}
		return std::unexpected(Error::iteration_limit);
	}
	Result<Vector> Spectrum::coefficients(Input x) const
	{
		auto y = mass.apply(x);
		if (!y)
			return std::unexpected(y.error());
		Vector out;
		for (auto& q : modes)
			out.push_back(dot(q, *y));
		return out;
	}
	Result<Vector> Spectrum::reconstruct(Input x) const
	{
		if (x.size() != modes.size())
			return std::unexpected(Error::size);
		Vector y(mass.rows());
		for (Index i = 0; i < x.size(); ++i)
			axpy(y, x[i], modes[i]);
		return y;
	}
	Result<Vector> Spectrum::project(Input x, Index begin, Index end) const
	{
		if (begin > end || end > modes.size())
			return std::unexpected(Error::index);
		auto w = coefficients(x);
		if (!w)
			return std::unexpected(w.error());
		for (Index i = 0; i < w->size(); ++i)
			if (i < begin || i >= end)
				(*w)[i] = 0;
		return reconstruct(*w);
	}
	Result<Spectrum> spectrum(const Matrix& k, const Matrix& m, SpectralOptions opt)
	{
		auto n = k.rows();
		if (!opt.count || opt.count > n || m.rows() != n || !(opt.shift > 0 && opt.cluster >= 0 && opt.tolerance > 0) ||
		    !std::isfinite(opt.shift + opt.tolerance + opt.cluster))
			return std::unexpected(Error::invalid);
		if (!symmetric(k) || !symmetric(m))
			return std::unexpected(Error::not_symmetric);
		Plan check, solver;
		auto valid = check.prepare(m);
		if (!valid)
			return std::unexpected(valid.error());
		auto shifted = combine(k, 1, m, opt.shift);
		if (!shifted)
			return std::unexpected(shifted.error());
		auto prep = solver.prepare(*shifted);
		if (!prep)
			return std::unexpected(prep.error());
		auto count = opt.count, block = count + std::min(n - count, std::max(Index{1}, opt.extra));
		if (block > 256)
			return std::unexpected(Error::size);
		Basis q(block, Vector(n));
		std::mt19937 engine{9109};
		for (auto& v : q)
			for (auto& x : v)
				x = static_cast<double>(engine()) / double(engine.max()) - .5;
		auto cluster = [&](double u, double v)
		{
			return std::abs(u - v) <= opt.cluster * std::max({1., std::abs(u), std::abs(v)});
		};
		double nk = norm(k.view().values), nm = norm(m.view().values);
		Workspace workspace;
		for (Index iteration = 1; iteration <= opt.iterations; ++iteration)
		{
			Basis mq;
			for (Index i = 0; i < block; ++i)
			{
				auto y = m.apply(q[i]);
				if (!y)
					return std::unexpected(y.error());
				auto r = solver.solve(*y, workspace);
				if (!r)
					return std::unexpected(r.error());
				if (!r->converged)
					return std::unexpected(Error::iteration_limit);
				q[i] = std::move(r->x);
				for (int pass = 0; pass < 2; ++pass)
					for (Index j = 0; j < i; ++j)
						axpy(q[i], -dot(mq[j], q[i]), q[j]);
				y = m.apply(q[i]);
				if (!y)
					return std::unexpected(y.error());
				double l = std::sqrt(dot(q[i], *y));
				if (!(l > 0) || !std::isfinite(l))
					return std::unexpected(Error::rank);
				for (auto& a : q[i])
					a /= l;
				for (auto& a : *y)
					a /= l;
				mq.push_back(std::move(*y));
			}
			Basis projected(block, Vector(block));
			for (Index i = 0; i < block; ++i)
			{
				auto y = k.apply(q[i]);
				if (!y)
					return std::unexpected(y.error());
				for (Index j = 0; j <= i; ++j)
					projected[i][j] = projected[j][i] = dot(q[j], *y);
			}
			auto eig = ritz::symmetric(std::move(projected), 2 * std::numeric_limits<double>::epsilon());
			if (!eig)
				return std::unexpected(eig.error());
			Basis updated(block, Vector(n));
			for (Index i = 0; i < block; ++i)
				for (Index j = 0; j < block; ++j)
					axpy(updated[i], eig->columns[i][j], q[j]);
			q.swap(updated);
			Spectrum out;
			bool done = true;
			for (Index i = 0; i < count; ++i)
			{
				double lambda = eig->values[i];
				auto v = k.apply(q[i]).value();
				axpy(v, -lambda, m.apply(q[i]).value());
				double r = norm(v);
				out.residuals.push_back(r);
				out.values.push_back(lambda);
				if (r > opt.tolerance * (nk + std::abs(lambda) * nm) * norm(q[i]))
					done = false;
				if (!i || !cluster(lambda, eig->values[i - 1]))
					out.boundaries.push_back(i);
			}
			if (done)
			{
				out.boundaries.push_back(count);
				out.cuts_cluster = count < n && cluster(eig->values[count - 1], eig->values[count]);
				out.iterations = iteration;
				out.solves = workspace.counters.solves;
				out.mass = m;
				out.cluster_tolerance = opt.cluster;
				out.right_confirmed = !out.cuts_cluster;
				q.resize(count);
				out.modes = std::move(q);
				return out;
			}
		}
		return std::unexpected(Error::iteration_limit);
	}
} // namespace almond::math::linalg::sparse
