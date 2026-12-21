#pragma once
#include "almond/math/calculus/quadrature/gauss.hpp"
#include "almond/math/spectral/psh/basis.hpp"
namespace almond::math::tests::cases::polarized
{
	using F = polarization::Frame<>;
	using D = F::Direction;
	using Light = polarization::Stokes<>;
	inline auto frame(double z, double phi) -> F
	{
		const double c = std::cos(phi), s = std::sin(phi), r = std::sqrt(1 - z * z);
		return F::make(linalg::make_vec(z * c, z * s, -r), linalg::make_vec(-s, c, 0.),
		               D{linalg::make_vec(r * c, r * s, z)})
		    .value();
	}
	template <class Fn>
	auto integrate(Fn fn) -> bool
	{
		constexpr double step = 2 * std::numbers::pi / 7;
		for (auto [z, w] : calculus::quadrature::rule5<double>)
			for (unsigned i = 0; i < 7; i++)
				if (!fn(frame(z, i * step), step * w))
					return false;
		return true;
	}
	/// Independent small-d finite sum for the -2 column of PolarSH (106).
	inline auto reference(int l, int m, double z, double phi) -> psh::Complex
	{
		auto fact = [](int n)
		{
			double p = 1;
			for (int i = 2; i <= n; i++)
				p *= i;
			return p;
		};
		const double c = std::sqrt(.5 * (1 + z)), s = std::sqrt(.5 * (1 - z));
		double d = 0;
		for (int k = std::max(0, -2 - m); k <= std::min(l - 2, l - m); k++)
			d += ((m + 2 + k) % 2 ? -1. : 1.) * std::pow(c, 2 * l - 2 - m - 2 * k) * std::pow(s, m + 2 + 2 * k) /
			     (fact(l - 2 - k) * fact(k) * fact(m + 2 + k) * fact(l - m - k));
		d *= std::sqrt((2 * l + 1) * fact(l - 2) * fact(l + 2) * fact(l + m) * fact(l - m) / (4 * std::numbers::pi));
		return {d * std::cos(m * phi), d * std::sin(m * phi)};
	}
} // namespace almond::math::tests::cases::polarized
