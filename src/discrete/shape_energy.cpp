#include "almond/math/discrete/shape_energy.hpp"
namespace almond::math::discrete
{
	SpinResult<FrameEnergy> frame_energy(const ShapeProblem& p, std::span<const Quaternion> q, Stiffness stiffness,
	                                     double bend_floor)
	{
		Id n = p.metric.faces.size();
		if (q.size() != n)
			return spin_error(SpinError::size);
		for (double a : stiffness)
			if (!std::isfinite(a) || a < 0)
				return spin_error(SpinError::invalid);
		for (Id i = 0; i < n; ++i)
			if (!(std::abs(length(q[i]) - 1) < 1e-9))
				return spin_error(SpinError::invalid, 2, i);
		FrameEnergy result;
		result.gradient.resize(n);
		result.correction.resize(n);
		result.tangent.resize(n);
		sp::Triplets entries;
		for (auto& pair : p.pairs)
		{
			auto i = pair.i, j = pair.j;
			auto t = pair.transition, inv = linalg::conjugate(t);
			auto a = t * q[i], d = q[j] - a, sum = q[j] + a;
			double r = length(sum);
			if (!(r > 1e-13))
				return spin_error(SpinError::antipodal, 1, pair.edge);
			PairEnergy local{sum * (1 / r), {}};
			auto mu = local.mean;
			auto axis = basis_spin(1);
			std::array<Quaternion, 4> u{identity_spin(), pair.z, axis, axis * pair.z};
			auto eps = stiffness;
			if (pair.prescribed)
			{
				if (!(bend_floor > 0) || !std::isfinite(bend_floor))
					return spin_error(SpinError::constraint, 1, pair.edge);
				eps[1] = std::max(eps[1], bend_floor);
			}
			Quaternion gd{}, gm{};
			for (Id k = 0; k < 4; ++k)
			{
				auto b = u[k] * mu;
				double s = inner(b, d), w = eps[k] * pair.weight;
				local.terms[k] = .5 * w * s * s;
				result.value += local.terms[k];
				gd = gd + b * (w * s);
				gm = gm + linalg::conjugate(u[k]) * d * (w * s);
				// Each frozen term is an outer product of an eight-entry row.
				std::array<Quaternion, 2> row{-(inv * b), b};
				for (Id l = 0; l < 8; ++l)
					for (Id h = 0; h < 8; ++h)
						entries.push_back({4 * (l < 4 ? i : j) + l % 4, 4 * (h < 4 ? i : j) + h % 4,
						                   w * row[l / 4].coefficients()[l % 4] * row[h / 4].coefficients()[h % 4]});
			}
			auto g = (gm - mu * inner(mu, gm)) * (1 / r);
			result.correction[i] = result.correction[i] + inv * g;
			result.correction[j] = result.correction[j] + g;
			result.gradient[i] = result.gradient[i] + inv * (g - gd);
			result.gradient[j] = result.gradient[j] + g + gd;
			result.edges.push_back(local);
		}
		for (Id i = 0; i < n; ++i)
		{
			auto g = result.gradient[i];
			auto v = g - q[i] * inner(q[i], g);
			result.tangent[i] = v;
			result.stationarity += inner(v, v);
		}
		result.stationarity = std::sqrt(result.stationarity);
		auto l = sp::Matrix::assemble(4 * n, 4 * n, entries, sp::Storage::csr, sp::Zeros::keep);
		if (!l || !std::isfinite(result.value) || !std::isfinite(result.stationarity))
			return spin_error(SpinError::non_finite);
		result.frozen = std::move(*l);
		return result;
	}
} // namespace almond::math::discrete
