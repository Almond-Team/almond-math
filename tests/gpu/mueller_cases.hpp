#pragma once
#include "almond/math/polarization/mueller.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	inline void mueller_cases(Suite& s, const Path& dir)
	{
		using namespace almond::math;
		using namespace polarization;
		constexpr double half = std::numbers::pi / 2;
		constexpr std::array angles{0., .341, -1.2, half};
		constexpr std::array phases{0., half, -half, 3.141592653589793};
		Words in;
		for (double psi : angles)
			for (double delta : phases)
				for (double v : {std::cos(psi), std::sin(psi), delta})
					in.push_back(std::bit_cast<unsigned>(float(v)));
		const auto out = s.run({dir / "mueller.spv"}, in, 160, 16);
		using F = Frame<>;
		auto f = F::along(F::Direction{linalg::make_vec(0., 0., 1.)}).value();
		const Stokes white{f, 1.};
		auto p = polarizer(f), crossed = polarizer(*f.twist(half)), diag = polarizer(*f.twist(half / 2));
		std::size_t j = 0;
		for (double psi : angles)
			for (double delta : phases)
			{
				auto g = *f.twist(psi);
				const auto ext = compose(*reframe(crossed, g, f), *reframe(p, f, g)).value();
				const auto plate = compose(*reframe(*retarder(f, delta), g, f), *reframe(diag, f, g)).value();
				auto y = plate.apply(white).value();
				std::array cpu{p.apply(white)->i, ext.apply(white)->i, y.i, y.q, y.u, y.v};
				std::array expected{.5, 0., .5, 0., .5 * std::cos(delta), .5 * std::sin(delta)};
				for (unsigned k = 0; k < 6; k++)
					s.check({"mueller", "crossed,phase"}, j + k + 1, cpu[k], std::bit_cast<float>(out[j + k + 1]),
					        expected[k]);
				for (unsigned k : {0u, 7u, 8u, 9u})
				{
					double ref = k == 7 ? 2. : 0.;
					s.check({"mueller", "frame", Rule::category}, j + k, ref, out[j + k], ref);
				}
				j += 10;
			}
	}
} // namespace gpu_tests
