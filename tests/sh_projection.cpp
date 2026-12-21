#include "almond/math/spectral/sh/projection.hpp"
#include "cases/harmonics.hpp"
#include "harmonic_cases.hpp"
namespace almond::math::tests
{
	auto sh_projection() -> bool
	{
		using namespace cases::harmonics;
		if (sh::latlong(0, 0, 0, 0) || sh::cube(sh::Face::positive_x, 2, 2, 1) || sh::Projection<>::make(SIZE_MAX, 3) ||
		    sh::Projection<>::make(1, 0))
			return false;
		for (bool cube : {false, true})
		{
			double last = 1;
			for (unsigned edge : {8u, 16u, 32u})
			{
				auto projection = sh::Projection<>::make(3, 3).value();
				double area = 0;
				for (unsigned face = 0; face < (cube ? 6u : 1u); ++face)
					for (unsigned y = 0; y < edge; ++y)
						for (unsigned x = 0; x < (cube ? edge : edge * 2); ++x)
						{
							const auto node = cube ? sh::cube(static_cast<sh::Face>(face), edge, x, y) :
							                         sh::latlong(edge * 2uz, edge, x, y);
							if (!node || !(node->solid_angle > 0))
								return false;
							area += node->solid_angle;
							const auto sample = reference(node->direction, 2, 0);
							if (!projection.add(*node, std::array{1., -2., sample}))
								return false;
						}
				if (std::abs(area - 4 * std::numbers::pi) > 1e-11)
					return false;
				const auto c = std::as_const(projection).coefficients();
				if (std::abs(c(0, 0) - std::sqrt(4 * std::numbers::pi)) > 1e-11 || c(0, 1) != -2 * c(0, 0))
					return false;
				double worst = 0;
				for (unsigned i = 1; i < 16; ++i)
					worst = std::max(worst, std::abs(c(i, 0)));
				for (const auto& d : directions)
				{
					const auto value = projection.evaluate<3>(d);
					if (!value)
						return false;
					worst = std::max({worst, std::abs((*value)[0] - 1), std::abs((*value)[1] + 2),
					                  std::abs((*value)[2] - reference(d, 2, 0))});
				}
				if (!(worst < last * .4 && worst < 6. / (edge * edge)))
					return false;
				last = worst;
				projection.clear();
				if (projection.evaluate<3>(directions[0]).value() != std::array<double, 3>{} ||
				    projection.add({directions[0], 1}, std::array{double(NAN), 0., 1.}))
					return false;
			}
		}
		return true;
	}
} // namespace almond::math::tests
