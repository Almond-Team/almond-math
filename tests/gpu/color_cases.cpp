#include "almond/math/gpu/packing.hpp"
#include "almond/math/graphics/hdr.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	namespace
	{
		auto aces(Direction v) -> Direction
		{
			const auto [r, g, b] = v;
			auto fit = [](double x)
			{
				return ((x + .0245786) * x - .000090537) / (.238081 + x * (.432951 + .983729 * x));
			};
			auto x = fit(.59719 * r + .35458 * g + .04823 * b), y = fit(.076 * r + .90834 * g + .01566 * b),
				 z = fit(.0284 * r + .13383 * g + .83777 * b);
			return {std::clamp(1.60475 * x - .53108 * y - .07367 * z, 0., 1.),
			        std::clamp(-.10208 * x + 1.10813 * y - .00605 * z, 0., 1.),
			        std::clamp(-.00327 * x - .07276 * y + 1.07602 * z, 0., 1.)};
		}
	} // namespace
	void color_cases(Suite& s)
	{
		namespace gr = almond::math::graphics;
		namespace la = almond::math::linalg;
		std::vector<std::array<float, 4>> rows{{0, 0, 0, 0},
		                                       {1, 1, 1, 0},
		                                       {.5, .5, .5, 1},
		                                       {.18f, .18f, .18f, 0},
		                                       {1, 0, 0, 0},
		                                       {0, 1, 0, 0},
		                                       {0, 0, 1, 0},
		                                       {4, 2, 1, 1},
		                                       {-1, 0, .2f, 0},
		                                       {50, 10, 2, 0},
		                                       {std::numeric_limits<float>::infinity(), 0, 0, 0},
		                                       {std::numeric_limits<float>::quiet_NaN(), 0, 0, 0}};
		for (float t : {.0031308f, .04045f})
			rows.push_back({std::nextafter(t, 0.f), t, std::nextafter(t, 1.f), 0});
		Words input;
		for (auto row : rows)
			for (float x : row)
				input.push_back(std::bit_cast<unsigned>(x));
		for (auto kind : {"source", "ir"})
		{
			auto out = s.run({s.root / "precise-column" / kind / "color.spv"}, input, 24 * rows.size(),
			                 static_cast<unsigned>(rows.size()));
			for (std::size_t i = 0; i < rows.size(); ++i)
			{
				auto [r, g, b, ev] = rows[i];
				auto word = [&](unsigned j)
				{
					return out.at(i * 24 + j);
				};
				auto check = [&](unsigned j, double cpu, double ref)
				{
					s.check({"color", "D65"}, i * 24 + j, cpu, std::bit_cast<float>(word(j)), ref);
				};
				const gr::HdrRgb<> x{la::make_vec(r, g, b)};
				auto lab = gr::to_oklab(x);
				auto linear = gr::bounded_color(x, gr::Gamut::reject);
				auto light = gr::tone_map(x, ev, gr::Tone::reinhard);
				auto fitted = gr::tone_map(x, ev, gr::Tone::aces_fitted);
				if (!std::isfinite(r))
				{
					require(!lab && !light && !fitted && word(18) == 1 && word(19) == 1 && word(20) == 1);
					continue;
				}
				require(lab && !word(18));
				auto back = gr::from_oklab(*lab);
				const auto ref = gr::to_oklab(gr::HdrRgb<double>{la::make_vec(double(r), double(g), double(b))});
				const double scale = std::exp2(double(ev));
				auto tone = aces({r * scale, g * scale, b * scale});
				for (unsigned k = 0; k < 3; ++k)
				{
					double a = rows[i][k];
					check(k, lab->lab[k], i == 1 ? (k ? 0. : 1.) : ref->lab[k]);
					check(3 + k, back->rgb[k], a);
					if (r < 0)
						require(!light && !fitted && word(19) == 2 && word(20) == 2);
					else
					{
						require(light && fitted && !word(19) && !word(20));
						check(6 + k, light->channels()[k], a * scale / (1. + a * scale));
						check(9 + k, fitted->channels()[k], tone[k]);
					}
					if (linear)
					{
						auto encoded = gr::to_srgb(*linear);
						auto decoded = gr::to_linear(*gr::Srgb<>::make(x.rgb));
						check(12 + k, encoded.channels()[k],
						      a <= .0031308f ? 12.92 * a : 1.055 * std::pow(a, 1. / 2.4) - .055);
						check(15 + k, decoded.channels()[k],
						      a <= .04045f ? a / 12.92 : std::pow((a + .055) / 1.055, 2.4));
					}
				}
				require(word(21) == (linear ? 0u : 8u));
				check(23, gr::bounded_color(x, gr::Gamut::clamp)->channels()[0], std::clamp(r, 0.f, 1.f));
				if (i == 2)
				{
					auto srgb = gr::to_srgb(*light).channels();
					auto packed = almond::math::gpu::pack_normalized(std::array{srgb[0], srgb[1], srgb[2], 1.f},
					                                                 almond::math::gpu::Normalization::unorm);
					s.check({"display", "EV1-Reinhard-sRGB", Rule::bits}, i, *packed, word(22), 0xffbcbcbcu);
				}
			}
		}
	}
} // namespace gpu_tests
