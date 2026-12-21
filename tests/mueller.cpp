#include "almond/math/polarization/mueller.hpp"
#include "harmonic_cases.hpp"
namespace almond::math::tests
{
	auto mueller() -> bool
	{
		using namespace polarization;
		constexpr double half = std::numbers::pi / 2;
		using F = Frame<>;
		auto f = F::along(F::Direction{linalg::make_vec(0., 0., 1.)}).value();
		const auto g = *f.twist(.341), h = *f.twist(half);
		Stokes white{f, 1.};
		auto p = polarizer(f), crossed = polarizer(h);
		if (p.apply(white)->i != .5 || compose(crossed, p) || crossed.apply(white) || retarder(f, NAN) ||
		    reframe(p, f, f.reversed()))
			return false;
		auto extinguished = compose(*reframe(crossed, g, f), *reframe(p, f, g)).value();
		if (std::abs(extinguished.apply(white)->i) > 1e-14)
			return false;
		auto wave = retarder(f, half).value();
		auto circle = wave.apply(Stokes{f, 1., 0., 1.}).value();
		if (std::abs(circle.v - 1) > 1e-14 || std::abs(circle.u) > 1e-14 || circle.i != 1)
			return false;
		auto diagonal = polarizer(*f.twist(half / 2));
		auto combined = compose(*reframe(wave, g, f), *reframe(diagonal, f, g)).value();
		auto result = combined.apply(white).value();
		return std::abs(result.v - .5) < 1e-14 && std::abs(result.i - .5) < 1e-14 &&
		       std::abs(result.q) + std::abs(result.u) < 1e-14;
	}
} // namespace almond::math::tests
