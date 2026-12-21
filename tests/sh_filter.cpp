#include "../examples/sh_environment.hpp"
#include "almond/math/spectral/sh/filter.hpp"
#include "almond/math/spectral/sh/projection.hpp"
#include "cases/harmonics.hpp"
#include "harmonic_cases.hpp"
namespace almond::math::tests
{
	auto sh_filter() -> bool
	{
		using namespace sh;
		constexpr double pi = std::numbers::pi;
		// Rotate L=(1+x, 1+y, 1+z) by +90 degrees about Z and observe along +Y.
		constexpr unsigned width = 128, height = 64;
		std::vector<double> rgb(std::size_t{width} * height * 3);
		for (unsigned i = 0; i < std::size_t{width} * height; ++i)
		{
			const auto d = latlong(width, height, i % width, i / width).value().direction;
			for (unsigned j = 0; j < 3; ++j)
				rgb[3 * i + j] = 1 + d.coordinates()[j];
		}
		auto r = lie::SO<3, double>::identity().matrix();
		r(0, 0) = r(1, 1) = 0;
		r(0, 1) = -1;
		r(1, 0) = 1;
		const auto env = examples::diffuse_environment(
			*MatrixView<const double>::make(std::span<const double>{rgb}, std::size_t{width} * height, 3, 3, 1), width,
			lie::SO<3, double>::from_matrix(r).value(), cases::harmonics::directions[1]);
		if (!env || std::abs((*env)[0] - 5. / 3) > 3e-4 || std::abs((*env)[1] - 1) > 3e-4 ||
		    std::abs((*env)[2] - 1) > 3e-4)
			return false;
		const std::array target{1., 2. / 3, .25, 0., -1. / 24, 0., 1. / 64};
		for (unsigned i = 0; i < target.size(); ++i)
			if (std::abs(lambert_multiplier(i, Lambert::unit_albedo) - target[i]) > 1e-14 ||
			    std::abs(lambert_multiplier(i, Lambert::irradiance) - pi * target[i]) > 1e-14)
				return false;
		if (std::abs(zonal_multiplier(0, std::sqrt(4 * pi)) - 4 * pi) > 1e-13)
			return false;
		for (auto response : {Lambert::irradiance, Lambert::unit_albedo})
		{
			auto map = Projection<>::make(3, 3).value();
			std::array<double, 4> gains;
			for (unsigned l = 0; l < 4; ++l)
				gains[l] = lambert_multiplier(l, response);
			const std::array color{.25, .5, 2.};
			for (unsigned c = 0; c < 3; ++c)
				map.coefficients()(0, c) = color[c] * std::sqrt(4 * pi);
			if (!filter(map.coefficients(), gains))
				return false;
			for (const auto& d : cases::harmonics::directions)
			{
				const auto out = map.evaluate<3>(d).value();
				for (unsigned j = 0; j < 3; ++j)
					if (std::abs(out[j] - color[j] * (response == Lambert::unit_albedo ? 1 : pi)) > 1e-13)
						return false;
			}
		}
		for (unsigned n : {64u, 256u, 1024u})
		{
			constexpr double c = .375;
			double sum = 0;
			for (unsigned i = 0; i < n; ++i)
				sum += 2 * c * (double(i) / n);
			if (sum / n != c * (1 - 1. / n))
				return false;
		}
		// The viewport adds the training offset and clamps only after linear evaluation.
		auto sky = Projection<>::make(0, 1).value();
		sky.coefficients()(0, 0) = -std::sqrt(4 * pi);
		const double raw = sky.evaluate<1>(cases::harmonics::directions[0]).value()[0];
		return std::abs(raw + 1) < 1e-13 && std::max(0., raw + .5) == 0.;
	}
} // namespace almond::math::tests
