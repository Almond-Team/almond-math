#include <numeric>
#include <random>

#include "almond/math/discrete/spin_transform.hpp"
namespace almond::math::discrete
{
	namespace
	{
		sp::Matrix restrict_to(const sp::Matrix& a, std::span<const Id> index)
		{
			std::vector<Id> local(a.rows(), a.rows());
			for (Id j = 0; j < index.size(); ++j)
				local[index[j]] = j;
			sp::Triplets entries;
			a.each(
				[&](Id i, Id j, double v)
				{
					if (local[i] != a.rows() && local[j] != a.rows())
						entries.push_back({local[i], local[j], v});
				});
			return sp::Matrix::assemble(index.size(), index.size(), entries).value();
		}
		void add(sp::Vector& v, double s, sp::Input u)
		{
			for (Id i = 0; i < v.size(); ++i)
				v[i] += s * u[i];
		}
		std::vector<Id> independent(const sp::Matrix& a, double tol)
		{
			using Row = std::map<Id, double>;
			std::vector<Row> columns(a.cols());
			double scale = 0;
			a.each(
				[&](Id i, Id j, double v)
				{
					columns[j][i] = v;
					scale = std::max(scale, std::abs(v));
				});
			std::vector<Id> keep;
			std::vector<Id> pivot(columns.size());
			for (Id j = 0; j < columns.size(); ++j)
			{
				auto& x = columns[j];
				for (auto k : keep)
				{
					auto it = x.find(pivot[k]);
					if (it == x.end())
						continue;
					double aij = it->second;
					for (auto [r, b] : columns[k])
						x[r] -= aij * b;
					x.erase(pivot[k]);
				}
				if (x.empty())
					continue;
				auto it = std::ranges::max_element(x, {},
				                                   [](const auto& p)
				                                   {
													   return std::abs(p.second);
												   });
				double d = it->second;
				if (std::abs(d) <= tol * scale)
					continue;
				pivot[j] = it->first;
				keep.push_back(j);
				for (auto& t : x)
					t.second /= d;
			}
			return keep;
		}
	} // namespace
	SpinResult<EnergyField> minimize(const SpinPencil& p, std::span<const Quaternion> reference, bool preserve_rms)
	{
		Id n = p.basis.rows() / 4;
		if (!reference.empty() && reference.size() != n)
			return spin_error(SpinError::size);
		auto goal = reference.empty() ? pack(Spinors(n, identity_spin())) : pack(reference);
		auto reduced = p.basis.apply(goal, 1, true);
		if (!reduced)
			return spin_error(SpinError::invalid);
		sp::Vector coefficients(p.h.rows());
		EnergyField result;
		for (Id component = 0; component < p.components; ++component)
		{
			std::vector<Id> index;
			for (Id i = 0; i < p.component.size(); ++i)
				if (p.component[i] == component)
					index.push_back(i);
			auto h = restrict_to(p.h, index), m = restrict_to(p.mass, index);
			auto count = std::min<Id>(index.size(), 8);
			double scale = sp::norm(h.view().values) / sp::norm(m.view().values);
			auto eig = sp::spectrum(h, m, {count, 12, 300, 1e-5 * std::max(1., scale), 1e-11, 1e-8});
			if (!eig)
				return spin_error(SpinError::solver, 0, component);
			auto multiplicity = eig->boundaries[1];
			sp::Vector target;
			double mass = p.area[component];
			for (auto i : index)
				target.push_back((*reduced)[i]);
			auto projected = eig->project(target, 0, multiplicity).value();
			double length = std::sqrt(sp::dot(projected, *m.apply(projected)));
			if (length < 1e-12)
			{
				projected = eig->modes[0];
				length = 1;
			}
			double rescale = preserve_rms ? std::sqrt(mass) : 1.;
			for (Id i = 0; i < index.size(); ++i)
				coefficients[index[i]] = projected[i] * rescale / length;
			result.multiplicity.push_back(multiplicity);
			result.cluster_cut.push_back(eig->cuts_cluster && multiplicity == count);
			result.scale.push_back(rescale);
			result.eigenvalues.push_back(eig->values.front());
			result.eigen_residual.push_back(eig->residuals.front());
			result.iterations += eig->iterations;
		}
		result.lambda = unpack(p.basis.apply(coefficients).value());
		result.residual = unpack(p.a.apply(coefficients).value());
		return result;
	}
	SpinResult<SignedSpectrum> signed_spectrum(const SpinPencil& p, Id per_branch, double tolerance, Id budget)
	{
		if (!per_branch || !budget || !(tolerance > 0) || !std::isfinite(tolerance))
			return spin_error(SpinError::invalid);
		double scale = sp::norm(p.s.view().values);
		bool hermitian = true;
		p.s.each(
			[&](Id i, Id j, double v)
			{
				if (std::abs(p.s.at(j, i) - v) > 1e-11 * scale)
					hermitian = false;
			});
		if (!hermitian)
			return spin_error(SpinError::not_hermitian);
		// ker H = ker A is contained in ker S. Keep independent columns of A as quotient coordinates.
		auto active = independent(p.a, 1e-11);
		auto h = restrict_to(p.h, active), s = restrict_to(p.s, active);
		SignedSpectrum result;
		Id n = active.size();
		result.common_kernel = p.h.cols() - n;
		result.infinite = n - independent(s, 1e-11).size();
		if (!n || result.infinite == n)
			return result;
		sp::Plan solver;
		if (!solver.prepare(h))
			return spin_error(SpinError::solver);
		sp::Basis q, hq;
		auto add_column = [&](sp::Vector v)
		{
			auto len = sp::norm(v);
			for (int pass = 0; pass < 2; ++pass)
				for (Id j = 0; j < q.size(); ++j)
					add(v, -sp::dot(v, hq[j]), q[j]);
			if (sp::norm(v) <= 1e-10 * len)
				return false;
			auto w = h.apply(v).value();
			auto norm = std::sqrt(sp::dot(v, w));
			if (!(norm > 0))
				return false;
			for (auto& a : v)
				a /= norm;
			for (auto& a : w)
				a /= norm;
			q.push_back(std::move(v));
			hq.push_back(std::move(w));
			return true;
		};
		auto limit = std::min({n, budget, Id{256}});
		std::mt19937 rng{214};
		Id cursor = 0;
		while (q.size() < limit)
		{
			bool accepted = false;
			if (q.size() >= 8 && cursor < q.size())
			{
				auto step = solver.solve(s.apply(q[cursor++]).value());
				if (!step || !step->converged)
					return spin_error(SpinError::solver);
				accepted = add_column(std::move(step->x));
				++result.iterations;
			}
			if (!accepted)
			{
				sp::Vector v(n);
				for (auto& a : v)
					a = static_cast<double>(rng()) / rng.max() - .5;
				if (!add_column(std::move(v)))
					break;
			}
		}
		auto size = q.size();
		sp::Basis reduced(size, sp::Vector(size));
		for (Id i = 0; i < size; ++i)
		{
			auto v = s.apply(q[i]).value();
			for (Id j = 0; j <= i; ++j)
				reduced[i][j] = reduced[j][i] = sp::dot(q[j], v);
		}
		auto eig = sp::ritz::symmetric(std::move(reduced), 1e-15);
		if (!eig)
			return spin_error(SpinError::solver);
		double cutoff = 1e-10 * sp::norm(eig->values);
		for (int sign : {-1, 1})
		{
			Id used = 0;
			for (Id i = 0; i < size && used < per_branch; ++i)
			{
				auto j = sign < 0 ? i : size - i - 1;
				auto nu = eig->values[j];
				if (sign * nu <= cutoff)
					break;
				auto gamma = 1 / nu;
				sp::Vector local(n), x(p.h.cols());
				for (Id k = 0; k < size; ++k)
					add(local, eig->columns[j][k], q[k]);
				for (Id k = 0; k < n; ++k)
					x[active[k]] = local[k];
				auto a = p.h.apply(x).value(), b = p.s.apply(x).value();
				double denom = sp::norm(a) + std::abs(gamma) * sp::norm(b);
				add(a, -gamma, b);
				auto residual = sp::norm(a) / denom;
				if (!(residual <= tolerance))
					return spin_error(SpinError::solver);
				result.modes.push_back({gamma, residual, unpack(p.basis.apply(x).value())});
				++used;
			}
		}
		if (result.modes.empty())
			return spin_error(SpinError::solver);
		return result;
	}
} // namespace almond::math::discrete
