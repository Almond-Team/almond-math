#include "almond/math/calculus/quadrature/gauss.hpp"
#include "almond/math/spectral/sh/projection.hpp"
#include "cases/harmonics.hpp"
#include "harmonic_cases.hpp"
namespace almond::math::tests
{
	auto sh_gram() -> bool
	{
		using namespace cases::harmonics;
		for (unsigned azimuths : {7u, 6u})
		{
			auto gram = sh::Projection<>::make(3, 16).value();
			const double step = 2 * std::numbers::pi / azimuths;
			for (auto [z, w] : calculus::quadrature::rule5<double>)
			{
				const double r = std::sqrt(1 - z * z);
				for (unsigned i = 0; i < azimuths; ++i)
				{
					const D d{linalg::make_vec(r * std::cos(i * step), r * std::sin(i * step), z)};
					std::array<double, 16> fields;
					for (unsigned l = 0; l <= 3; ++l)
						for (int m = -int(l); m <= int(l); ++m)
							fields[*sh::index(l, m)] = reference(d, l, m);
					if (!gram.add({d, step * w}, fields))
						return false;
				}
			}
			const auto matrix = gram.coefficients();
			for (unsigned i = 0; i < 16; ++i)
				for (unsigned j = 0; j < 16; ++j)
				{
					const double norm = azimuths == 7 ? 1. : (i == 9 ? 0. : i == 15 ? 2. : 1.);
					if (std::abs(matrix(i, j) - (i == j ? norm : 0.)) > 2e-13)
						return false;
				}
		}
		return true;
	}
} // namespace almond::math::tests
