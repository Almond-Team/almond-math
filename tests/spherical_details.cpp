#include <numeric>

#include "almond/math/wavelet/panorama.hpp"
#include "almond/math/wavelet/sphere.hpp"
#include "fourier_cases.hpp"
namespace almond::math::tests
{
	auto spherical_details() -> bool
	{
		using namespace wavelet;
		constexpr double pi = std::numbers::pi;
		for (unsigned d = 0; d < 5; d++)
		{
			auto sphere = Sphere::make(d).value();
			auto n = sphere.size();
			std::vector<double> field(n), coeff(n), out(n), ref(n, .5);
			double area = 0;
			for (std::size_t i = 0; i < n; i++)
			{
				area += sphere.area(i);
				field[i] = std::sin(double(i));
			}
			if (std::abs(area - 4 * pi) > 1.e-11)
				return false;
			sphere.transform(field, coeff, false, ref).value();
			sphere.transform(coeff, out, true, ref).value();
			for (std::size_t i = 0; i < n; ++i)
				if (std::abs(out[i] - field[i]) > 1.e-13)
					return false;
			std::ranges::fill(field, 3.);
			sphere.transform(field, coeff).value();
			for (std::size_t i = 0; i < n; ++i)
				if (std::abs(coeff[i] - (i < 8 ? 3. : 0.)) > 1.e-13)
					return false;
			if (d == 1)
				for (unsigned j = 0; j < 4; j++)
				{
					std::ranges::fill(field, 0.);
					field[j] = 1;
					sphere.transform(field, coeff).value();
					if (j == 3 && std::abs(coeff[0] - .3509593122) > 1.e-10)
						return false;
					for (unsigned k = 0; k < 3; k++)
						if (coeff[8 + k] != (j == 3 ? -1. : j == k ? 1. : 0.))
							return false;
					sphere.transform(coeff, out, true).value();
					for (unsigned k = 0; k < 4; k++)
						if (std::abs(out[k] - field[k]) > 1.e-14)
							return false;
					std::fill(coeff.begin() + 8, coeff.end(), 0.);
					sphere.transform(coeff, out, true).value();
					double integral = 0;
					for (std::size_t i = 0; i < n; ++i)
						integral += sphere.area(i) * out[i];
					if (std::abs(integral - sphere.area(j)) > 1.e-14)
						return false;
				}
		}
		if (Sphere::make(10, 1024))
			return false;
		for (auto width : {5uz, 6uz})
		{
			std::vector<Texel> t(width * 4);
			for (std::size_t i = 0; i < t.size(); i++)
				t[i] = {double(i), 1};
			Panorama map{width, 4, t};
			auto at = [&](double u, double v)
			{
				return map.sample(u, v).value().levels[0].mean.value;
			};
			if (std::abs(at(-pi, .1) - at(pi, .1)) > 1e-14 ||
			    std::abs(at(.2, pi / 2 + .06) - at(pi + .2, pi / 2 - .06)) > 1.e-13 || at(0, pi / 2) != at(1, pi / 2))
				return false;
			// At the seam the top row interpolates its two endpoints and the reflected
			// neighbor samples the opposite meridian. Test an odd width half turn.
			double lon = -pi + pi / double(width);
			if (std::abs(at(lon, pi / 2 - pi / 16) - .25 * .5 * double(width)) > 1e-13)
				return false;
		}
		auto range = convert_depth({2., 1.}, .5, Depth::axial, Depth::range).value();
		if (range.value != 4 || convert_depth(range, .5, Depth::range, Depth::axial)->value != 2 ||
		    convert_depth(range, 0, Depth::axial, Depth::range))
			return false;
		const std::array<double, 4> w{1, 1, 1, 1};
		if (reduce({}, w, Occlusion::layers)->count != 0)
			return false;
		std::array<Texel, 4> pixels{{{2, 1, 1}, {4, 1, 1}, {10, 1, 2}, {}}};
		auto mixed = reduce(pixels, w, Occlusion::layers).value();
		auto recovered = mixed.restore();
		if (mixed.count != 2 || mixed.levels[0].mask != 3 || mixed.levels[0].mean.value != 3 ||
		    mixed.levels[1].mean.value != 10 || mixed.levels[0].mean.coverage != .5 ||
		    reduce(pixels, w, Occlusion::blend)->count != 1)
			return false;
		for (int i = 0; i < 4; i++)
			if (recovered[i].layer != pixels[i].layer || recovered[i].value != pixels[i].value ||
			    recovered[i].coverage != pixels[i].coverage)
				return false;
		return true;
	}
} // namespace almond::math::tests
