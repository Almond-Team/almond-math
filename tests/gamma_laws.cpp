#include <numbers>

#include "almond/math/probability/dirichlet.hpp"

namespace almond::math::tests
{
	auto gamma_laws() -> bool
	{
		using namespace probability;
		constexpr Support domain{8, 2};
		const auto shape = linalg::make_vec(2., 3., 1.);
		const auto gamma = *Gamma::make(domain, 2., 1.);
		const auto beta = *Beta::make(domain, 2., 3.);
		const auto dir = *Dirichlet<3>::make(domain, shape);
		const auto arcsine = *Beta::make(domain, .5, .5);
		const auto root = *Gamma::make(domain, .5, 1);
		for (double x : {.015625, .125, .25, .5, .875, .99})
		{
			if (std::abs(*arcsine.cdf(x) - 2 * std::asin(std::sqrt(x)) / std::numbers::pi) > 1e-13 ||
			    std::abs(*root.survival(8 * x) - std::erfc(std::sqrt(8 * x))) > 1e-13)
				return false;
		}
		if (Gamma::make(domain, 0, 1) || Beta::make(domain, 2, -1) ||
		    Dirichlet<3>::make(domain, linalg::make_vec(0., 2., 3.)) ||
		    dir.pdf(linalg::make_vec(.1, .2, .3)).status() != WeightStatus::outside ||
		    gamma.sample({}, {}, 0) != std::unexpected(NumericError::no_convergence) ||
		    beta.sample({}, {}, 0) != std::unexpected(NumericError::no_convergence) ||
		    dir.sample({}, {}, 0) != std::unexpected(NumericError::no_convergence) ||
		    dir.sample({}, {0, 0, ~0u, 0}) != std::unexpected(NumericError::out_of_range))
			return false;
		if (std::abs(*gamma.survival(8) - 9 * std::exp(-8)) > 1e-14 || std::abs(*beta.cdf(.5) - .6875) > 1e-14 ||
		    Gamma::make(domain, .5, 1)->pdf(0).status() != WeightStatus::singular ||
		    Beta::make(domain, 1, 3)->pdf(0).value() < 2.99999999999)
			return false;
		for (double q : {1e-10, .125, .5, .75, 1. - 1e-10})
		{
			const auto g = gamma.quantile(q), b = beta.quantile(q);
			if (!g || !b || std::abs(*gamma.cdf(*g) - q) > 1e-12 || std::abs(*beta.cdf(*b) - q) > 1e-12)
				return false;
		}
		// Independent midpoint quadratures. Transform the simplex with (u,(1-u)v,(1-u)(1-v)).
		double a = 0, b = 0, c = 0;
		constexpr int n = 256;
		for (int i = 0; i < n; ++i)
		{
			const auto u = (i + .5) / n;
			a += gamma.pdf(40 * u).value() * 40 / n;
			b += beta.pdf(u).value() / n;
			for (int j = 0; j < n; ++j)
			{
				const auto v = (j + .5) / n;
				c += dir.pdf(linalg::make_vec(u, (1 - u) * v, (1 - u) * (1 - v))).value() * (1 - u) / (n * n);
			}
		}
		if (std::abs(a - 1) > .0011 || std::abs(b - 1) > 3e-5 || std::abs(c - 1) > 6e-5)
			return false;
		constexpr unsigned repeats = 16, count = 4096;
		constexpr double samples = double(repeats) * count;
		double gsum = 0, bsum = 0, gsq = 0, bsq = 0;
		std::array<double, 3> mean{};
		std::array<std::array<double, 3>, 3> cov{};
		const auto half = *Gamma::make(domain, .5, 2);
		for (unsigned r = 0; r < repeats; ++r)
			for (unsigned i = 0; i < count; ++i)
			{
				const sampling::Stream key{123456789, r};
				const auto g = half.sample(key, {i, 0, 0}), p = beta.sample(key, {i, 0, 4});
				const auto point = dir.sample(key, {i, 0, 12});
				if (!g || !p || !point || point->weight.status() != WeightStatus::inside)
					return false;
				gsum += g->value;
				bsum += p->value;
				gsq += g->value * g->value;
				bsq += p->value * p->value;
				const auto& x = point->value;
				for (std::size_t j = 0; j < 3; ++j)
				{
					mean[j] += x[j];
					for (std::size_t k = 0; k < 3; ++k)
						cov[j][k] += (x[j] - shape[j] / 6) * (x[k] - shape[k] / 6);
				}
			}
		for (std::size_t j = 0; j < 3; ++j)
		{
			if (std::abs(mean[j] / samples - shape[j] / 6) > .005)
				return false;
			for (std::size_t k = 0; k < 3; ++k)
				if (std::abs(cov[j][k] / samples - shape[j] * ((j == k ? 6. : 0.) - shape[k]) / 252) > .0015)
					return false;
		}
		return std::abs(gsum / samples - 1) < .035 && std::abs(bsum / samples - .4) < .005 &&
		       std::abs(gsq / samples - 3) < .24 && std::abs(bsq / samples - .2) < .005;
	}
} // namespace almond::math::tests
