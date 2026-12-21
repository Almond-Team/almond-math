#include <DirectXSH.h>
#include <iostream>

#include "cases/harmonics.hpp"

namespace
{
	float lichtfeld(float x, float y, float z, unsigned basis)
	{
		const unsigned effective_degree = 3;
		float result = 0;
		const auto coeff = [&](unsigned i)
		{
			return i + 1 == basis ? 1.f : 0.f;
		};
#include "lighting.inl"
		return basis ? result : SH_C0;
	}
} // namespace
auto main() -> int
{
	using namespace almond::math;
	double dx = 0, lf = 0;
	for (const auto& d : tests::cases::harmonics::directions)
	{
		const auto u = linalg::try_normalize(d.coordinates()).value();
		const float x = static_cast<float>(u[0]), y = static_cast<float>(u[1]), z = static_cast<float>(u[2]);
		float reference[16]{};
		DirectX::XMSHEvalDirection(reference, 4, DirectX::XMVectorSet(x, y, z, 0));
		const auto actual = sh::low_basis(d).value();
		for (unsigned i = 0; i < 16; ++i)
		{
			dx = std::max(dx, std::abs(reference[i] - actual[i]));
			lf = std::max(lf, std::abs(lichtfeld(x, y, z, i) - actual[i]));
		}
	}
	std::cout << "DirectXSH max_abs=" << dx << " LichtFeld max_abs=" << lf << '\n';
	return dx <= 2e-6 && lf <= 2e-6 ? 0 : 1;
}
