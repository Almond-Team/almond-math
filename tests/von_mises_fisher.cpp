#include "almond/math/calculus/quadrature/gauss.hpp"
#include "almond/math/probability/von_mises_fisher.hpp"

namespace almond::math::tests
{
	auto directional_law() -> bool
	{
		using Law = probability::VonMisesFisher<geometry::frame::World>;
		using Dir = Law::Direction;
		const auto make = [](double x, double y, double z)
		{
			return Dir{linalg::make_vec<double, geometry::frame::World>(x, y, z)};
		};
		const auto axis = make(0, 0, 1);
		constexpr probability::Support domain{15, 4};
		if (Law::make(domain, axis, -1) || Law::make(domain, Dir{}, 0))
			return false;
		for (auto k : {0., 1e-14, 1e-8, 1., 32., 256.})
		{
			const auto law = *Law::make(domain, axis, k);
			if (k == 0 && std::abs(law.pdf(axis).value() - 1 / (4 * std::numbers::pi)) > 1e-15)
				return false;
			if (law.pdf(make(0, 0, 2)).status() != probability::WeightStatus::outside || law.transform(0, 1))
				return false;
			double sum = 0;
			constexpr unsigned slices = 2048;
			for (unsigned i = 0; i < slices; ++i)
				for (auto [node, w] : calculus::quadrature::rule5<double>)
				{
					const auto z = (2. * i + 1 + node) / slices - 1;
					sum += w * law.pdf(make(std::sqrt(1 - z * z), 0, z)).value();
				}
			if (std::abs(2 * std::numbers::pi * sum / slices - 1) > 2e-12)
				return false;
		}
		const auto law = *Law::make(domain, make(1, 2, -2), 1000);
		const auto unit = make(1. / 3, 2. / 3, -2. / 3);
		std::array<double, 3> mean{};
		constexpr unsigned count = 4096, repeats = 16;
		for (unsigned r = 0; r < repeats; ++r)
			for (unsigned i = 0; i < count; ++i)
			{
				auto p = law.sample({123456789, r}, {i});
				if (!p || p->weight.value() <= 0)
					return false;
				for (std::size_t k = 0; k < 3; ++k)
					mean[k] += p->value.coordinates()[k];
			}
		for (std::size_t k = 0; k < 3; ++k)
			if (std::abs(mean[k] / (count * repeats) - .999 * unit.coordinates()[k]) > .0008)
				return false;
		return true;
	}
} // namespace almond::math::tests
