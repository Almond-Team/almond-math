#pragma once
#include <numeric>

#include "almond/math/spectral/sh/projection.hpp"
#include "almond/math/wavelet/panorama.hpp"
#include "almond/math/wavelet/sphere.hpp"
namespace almond::math::examples
{
	struct SphericalField
	{
		enum class Method
		{
			harmonics,
			wavelets,
			hybrid
		};
		static constexpr auto budget = 256uz;
		wavelet::Sphere sphere = wavelet::Sphere::make(4).value();
		std::vector<double> truth, grid, basis, base, detail, restored;
		std::array<double, budget> packed{};
		std::size_t harmonics;
		SphericalField(bool depth, Method method)
			: truth(sphere.size()), grid(truth), base(truth), detail(truth), restored(truth),
			  harmonics(method == Method::harmonics ? budget :
			            method == Method::hybrid    ? 64 :
			                                          0)
		{
			auto field = [depth](const auto& d)
			{
				return depth ? 4. + d[2] + (d[0] > .37 ? 1.5 : 0.) :
				               .7 + .3 * d[2] + 8 * std::pow(std::max(d[0], 0.), 64);
			};
			constexpr auto w = 129uz, h = 64uz;
			std::vector<wavelet::Texel> map(w * h);
			for (std::size_t j = 0; j < map.size(); j++)
				map[j] = {field(sh::latlong(w, h, j % w, j / w)->direction.coordinates()), 1, 0};
			const wavelet::Panorama pano{w, h, map, 0};
			basis.resize(grid.size() * harmonics);
			for (std::size_t j = 0; j < grid.size(); j++)
			{
				const auto dir = sphere.direction(j);
				const auto& d = dir.coordinates();
				truth[j] = field(d);
				grid[j] = pano.sample(std::atan2(d[1], d[0]), std::asin(d[2]))->levels[0].mean.value;
				if (harmonics)
					sh::basis(harmonics == budget ? 15 : 7, dir, std::span(basis).subspan(j * harmonics, harmonics))
						.value();
				for (std::size_t k = 0; k < harmonics; k++)
					packed[k] += sphere.area(j) * grid[j] * basis[j * harmonics + k];
			}
			if (harmonics < budget)
			{
				evaluate();
				sphere.transform(grid, detail, false, base).value();
				std::copy_n(detail.begin(), budget - harmonics,
				            packed.begin() + static_cast<std::ptrdiff_t>(harmonics));
			}
		}
		void evaluate()
		{
			for (std::size_t j = 0; j < base.size(); j++)
			{
				double sum = 0;
				for (std::size_t k = 0; k < harmonics; k++)
					sum += basis[j * harmonics + k] * packed[k];
				base[j] = sum;
			}
		}
		void reconstruct()
		{
			evaluate();
			if (harmonics == budget)
				std::ranges::copy(base, restored.begin());
			else
			{
				std::ranges::fill(detail, 0.);
				std::copy_n(packed.begin() + static_cast<std::ptrdiff_t>(harmonics), budget - harmonics,
				            detail.begin());
				sphere.transform(detail, restored, true, base).value();
			}
		}
		double error(std::span<const double> a, std::span<const double> b) const
		{
			double total = 0;
			for (std::size_t i = 0; i < grid.size(); i++)
				total += sphere.area(i) * (a[i] - b[i]) * (a[i] - b[i]);
			return std::sqrt(total / (4 * std::numbers::pi));
		}
	};
} // namespace almond::math::examples
