#include "almond/math/polarization/stokes.hpp"
#include "almond/math/spin/spin2.hpp"
#include "harmonic_cases.hpp"
namespace almond::math::tests
{
	auto stokes() -> bool
	{
		using namespace polarization;
		using F = Frame<>;
		using D = F::Direction;
		constexpr double pi = std::numbers::pi;
		const auto x = linalg::make_vec(1., 0., 0.), y = linalg::make_vec(0., 1., 0.), z = linalg::make_vec(0., 0., 1.);
		auto f = F::make(x, y, D{z}).value();
		if (F::make(x, -y, D{z}) || F::make(x, x, D{z}) || F::along(D{}) || F::make(x, y, D{x}) ||
		    !f.reversed().reversed().matches(f))
			return false;
		const auto dark = diagnose(Stokes{f}).value();
		if (!dark.physical || dark.dop || dark.dolp || dark.docp || dark.aolp)
			return false;
		auto circle = diagnose(Stokes{f, 2., 0., 0., -2.}).value();
		if (!circle.physical || circle.aolp || circle.docp != -1. || circle.dolp != 0. || circle.dop != 1.)
			return false;
		Stokes invalid{f, 1., 3., -4., 0.};
		if (diagnose(invalid)->physical || diagnose(Stokes{f, -1.})->physical ||
		    !diagnose(*limit_polarization(invalid), 1e-14)->physical || diagnose(Stokes{f, NAN}) ||
		    diagnose(invalid, -1) || *diagnose(invalid)->aolp < pi / 2)
			return false;
		const Stokes beam{f, 1., 1., 0., 0.};
		auto quarter = change_frame(beam, *f.twist(pi / 4)).value();
		if (quarter.i != 1 || std::abs(quarter.q) > 1e-14 || std::abs(quarter.u + 1) > 1e-14 || quarter.v != 0)
			return false;
		for (double psi : {pi / 4, -.23, pi, 2 * pi})
		{
			auto phase = numbers::conjugate(spin::Spin2<double>::rotation(psi)->raw());
			auto expected = phase * phase * phase * phase;
			auto actual = change_frame(beam, *f.twist(psi)).value();
			if (std::hypot(expected.real - actual.q, expected.imaginary - actual.u) > 1e-14)
				return false;
		}
		auto opposite = f.reversed();
		if (change_frame(beam, opposite) || transport(beam, opposite).error() != NumericError::degenerate)
			return false;
		auto mid = F::along(D{x + y}).value();
		auto halfway = transport(beam, mid).value();
		auto end = transport(halfway, opposite).value();
		auto back = transport(halfway, f).value();
		return std::abs(end.q + 1) < 1e-13 && std::abs(back.q - 1) < 1e-13 && std::abs(back.u) < 1e-13;
	}
} // namespace almond::math::tests
