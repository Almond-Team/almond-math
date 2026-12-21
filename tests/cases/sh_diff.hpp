#pragma once
#include "almond/math/spectral/sh/differential.hpp"
#include "harmonics.hpp"
namespace almond::math::tests::cases::harmonics
{
	template <std::size_t L>
	struct Derivatives
	{
		static constexpr auto n = *sh::size(L);
		std::array<double, n> c{}, dc{};
		linalg::Vec3<double> tangent = linalg::make_vec(.25, -.5, .75);
		double seed = -.5;
		Derivatives()
		{
			for (std::size_t i = 0; i < n; ++i)
			{
				c[i] = double(int((5 * i) % 13) - 6) / 16.;
				dc[i] = double(int((7 * i) % 11) - 4) / 32.;
			}
		}
		auto difference(D d) const -> double
		{
			const auto f = [&](double h)
			{
				std::array<double, n> y{};
				sh::basis(L, D{d.coordinates() + scale(tangent, h)}, y).value();
				double sum = 0;
				for (std::size_t i = 0; i < n; ++i)
					sum += (c[i] + h * dc[i]) * y[i];
				return sum;
			};
			constexpr double h = 0x1p-19;
			return (f(h) - f(-h)) / (2 * h);
		}
	};
} // namespace almond::math::tests::cases::harmonics
