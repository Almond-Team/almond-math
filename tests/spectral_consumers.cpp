#include "../examples/field_regression.hpp"
#include "../examples/spherical_field.hpp"
#include "../examples/stokes_field.hpp"
#include "cases/polarized.hpp"
#include "fourier_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		auto polarized_sky() -> bool
		{
			using namespace cases::polarized;
			psh::Coefficients<3> sky{};
			std::array<double, 16> coefficients{};
			if (!integrate(
					[&](F f, double weight)
					{
						const auto z = f.d()[2];
						Light y{f};
						y.i = 1 + .5 * z;
						y.q = reference(2, 0, z, 0).real;
						std::array<double, 16> basis{};
						sh::basis(3, D{f.d()}, basis).value();
						for (std::size_t j = 0; j < basis.size(); ++j)
							coefficients[j] += weight * basis[j] * y.i;
						return psh::Basis<3>::make(f)->accumulate(sky, y, weight).has_value();
					}))
				return false;
			for (std::size_t i = 0; i < coefficients.size(); ++i)
				if (std::abs(coefficients[i] - sky.data[i]) > 1.e-13)
					return false;
			for (double z : {-.8, 0., .4, 1.})
			{
				auto f = frame(z, .33);
				auto a = examples::analyzer_intensity(sky, f).value();
				auto b = examples::analyzer_intensity(sky, f.twist(std::numbers::pi / 2).value()).value();
				if (std::abs(a + b - (1 + .5 * z)) > 1.e-12 || std::abs(a - b - reference(2, 0, z, 0).real) > 1.e-12)
					return false;
			}
			return true;
		}
		auto depth() -> bool
		{
			using Field = examples::SphericalField;
			Field hybrid(true, Field::Method::hybrid);
			hybrid.reconstruct();
			if (std::abs(hybrid.error(hybrid.truth, hybrid.grid) - .08089150627) > 1e-7 ||
			    std::abs(hybrid.error(hybrid.grid, hybrid.restored) - .13887694913) > 1e-7)
				return false;
			// Predict missing residuals on a separate sphere. Never use held-out depths in the transform.
			examples::FieldRegression regression(true, 32, 4);
			if (!regression.fit(regression.model))
				return false;
			auto prediction = regression.predict().value();
			auto sphere = wavelet::Sphere::make(3).value();
			gp::Vector prior(sphere.size()), map(prior), detail(prior), reconstructed(prior);
			for (std::size_t i = 0; i < map.size(); ++i)
				map[i] = prior[i] = 4 + sphere.direction(i).coordinates()[2];
			for (std::size_t i = 0; i < 32; ++i)
				map[(197 * i + 11) % map.size()] = regression.obs[i];
			for (std::size_t i = 0; i < 16; ++i)
				map[(197 * (32 + i) + 11) % map.size()] = prediction.mean[i];
			sphere.transform(map, detail, false, prior).value();
			sphere.transform(detail, reconstructed, true, prior).value();
			for (std::size_t i = 0; i < map.size(); ++i)
				if (std::abs(map[i] - reconstructed[i]) > 1.e-12)
					return false;
			double square = 0;
			for (std::size_t i = 0; i < 16; ++i)
			{
				const double delta = reconstructed[(197 * (32 + i) + 11) % map.size()] - regression.truth[i];
				square += delta * delta;
			}
			return std::abs(std::sqrt(square / 16) - .03073028820) < 1e-7;
		}
	} // namespace
	auto spectral_consumers() -> bool
	{
		return polarized_sky() && depth();
	}
} // namespace almond::math::tests
