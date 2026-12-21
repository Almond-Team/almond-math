#include "almond/math/batch/sampling.hpp"
#include "almond/math/calculus/quadrature.hpp"
#include "almond/math/graphics/color.hpp"
#include "almond/math/interpolation/grid.hpp"
#include "almond/math/polynomial/bernstein.hpp"
#include "almond/math/polynomial/chebyshev.hpp"
#include "almond/math/polynomial/evaluate.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	namespace
	{
		using namespace almond::math;
		namespace poly = almond::math::polynomial;
		namespace q = calculus::quadrature;
		constexpr std::array counts{0u, 1u, 63u, 64u, 65u, 137u};
		void kernels(Suite& s, const Path& dir, unsigned n)
		{
			Words data(1 + 14 * n, 0xfefefefeu);
			constexpr std::array c{1.f, -2.f, 3.f};
			for (unsigned i = 0; i < n; ++i)
			{
				float x = i + 1 == n ? 2.f : i + 2 == n ? std::nextafter(2.f, 0.f) : float(i % 33) / 16 - 1;
				float t = i == 0 ? .5f : float(i % 31) / 30;
				float z = 1 / std::sqrt(3.f);
				unsigned j = 1 + i * 14;
				for (float v : {x, t, c[0], c[1], c[2], 1.f, -.5f, -.75f, -z, z, 1.f, 1.f, 2.f})
					data[j++] = std::bit_cast<unsigned>(v);
			}
			auto out = s.run({dir / "foundations.spv"}, data, 20uz * n, n);
			require(out.size() == 20uz * n);
			const poly::Polynomial<float, 2> p{c};
			const poly::Polynomial<float, 2, poly::Basis::bernstein> b{c};
			const poly::Polynomial<float, 2, poly::Basis::chebyshev> cheb{c, {-1, 1}};
			auto gaussian = q::fixed(
				0.f, 2.f,
				[](float u)
				{
					return u * u * u;
				},
				q::Options<float>{q::Rule::gauss2});
			require(bool(gaussian));
			for (unsigned i = 0; i < n; ++i)
			{
				auto get = [&](unsigned k)
				{
					return std::bit_cast<float>(data[1 + 14 * i + k]);
				};
				const float x = get(0), t = get(1);
				const double u = x, r = t, ref = 1 - 2 * u + 3 * u * u, der = -2 + 6 * u;
				auto pair = poly::value_derivative(p, x);
				std::array<float, 3> scratch{};
				auto bern = poly::de_casteljau(b, t, scratch).value();
				auto cl = poly::clenshaw(cheb, t).value();
				auto check = [&](unsigned k, double cpu, double expected)
				{
					s.check(
						{"local-" + std::to_string(k), "FP32 precise-column", Rule::numeric, 2e-6, k == 7 ? 0. : 3e-6},
						i, cpu, std::bit_cast<float>(out[20uz * i + k]), expected);
				};
				check(0, pair[0], ref);
				check(1, pair[1], der);
				check(2, poly::estrin(p, x), ref);
				check(3, cl, 1 - 2 * r + 3 * (2 * r * r - 1));
				check(4, bern, 1 - 6 * r + 8 * r * r);
				check(5, x == 2 ? 0.f : (1 + x / 2) / (1 - x / 2), x == 2 ? 0. : (1 + u / 2) / (1 - u / 2));
				require(out[20uz * i + 6] == (x == 2 ? 12u : 0u) && out[20uz * i + 19] == i,
				        "rational status or missing lane");
				check(7, 1 - x / 2, 1 - u / 2);
				check(8, pair[0], ref);
				check(9, pair[0], ref);
				check(10, pair[1], der);
				check(11, cl, 1 - 2 * r + 3 * (2 * r * r - 1));
				check(12, poly::horner<poly::Fusion::fused>(p, x), ref);
				check(13, std::lerp(1.f, -2.f, t), 1 - 3 * r);
				check(14, poly::horner(poly::Polynomial<float, 3>{{1, -2, 3, get(7)}}, t),
				      1 - 2 * r + 3 * r * r - .75 * r * r * r);
				check(15, t + 1, 1 + r);
				check(16, t + .5f, r + .5);
				check(17, gaussian.value, 4);
				check(18, bern, 1 - 6 * r + 8 * r * r);
				std::cout << "local-input\t" << dir.filename().string() << '\t' << n << '\t' << i;
				for (unsigned k = 0; k < 13; ++k)
					std::cout << '\t' << data[1 + 14 * i + k];
				std::cout << '\t' << out[20uz * i + 6] << '\n';
			}
		}
		template <class T>
		void volume(Suite& s, const Path& dir, unsigned n)
		{
			using namespace interpolation;
			constexpr bool bf = std::same_as<T, numbers::BF16>;
			constexpr std::array raw{.0713f, .1357f, .2222f, .3175f, .4201f, .544f, .6889f, .809f};
			std::array<T, 8> compact{};
			std::array<float, 8> actual{};
			for (unsigned i = 0; i < 8; ++i)
			{
				compact[i] = numbers::narrow<T>(raw[i]);
				actual[i] = numbers::widen(compact[i]);
			}
			std::array knots{0.f, 1.f};
			Axis<float> axis{knots};
			auto grid = TensorView<float, 3>::make(std::span{actual}, {2, 2, 2}, {1, 2, 4}).value();
			auto scalar = [&](auto p)
			{
				return GridWeights<float, 3>::prepare({axis, axis, axis}, p)
				    .and_then(
						[&](auto w)
						{
							return w.apply(grid);
						})
				    .transform(
						[](auto r)
						{
							return r.value;
						});
			};
			Words data(1 + n * 8, 0xdeadbeefu);
			data[0] = unsigned(bf);
			std::vector<float> positions(3uz * n + 3), values(n);
			std::vector<batch::SampleStatus> status(n);
			for (unsigned i = 0; i < n; ++i)
			{
				for (unsigned k = 0; k < 3; ++k)
				{
					float p = float((i * (1 + 4 * k) + 7 * k) % 127) / 127;
					positions[3uz * i + k] = p;
					data[1 + 8 * i + k] = std::bit_cast<unsigned>(p);
				}
				for (unsigned j = 0; j < 4; ++j)
					data[4 + 8 * i + j] = compact[2 * j].bits() | (unsigned(compact[2 * j + 1].bits()) << 16);
			}
			auto channel = [&](unsigned k)
			{
				return StridedSpan<const float>::make(std::span<const float>{positions}.subspan(k), n, 3).value();
			};
			require(bool(batch::sample(std::array{channel(0), channel(1), channel(2)},
			                           StridedSpan<float>::make(std::span{values}, n).value(),
			                           StridedSpan<batch::SampleStatus>::make(std::span{status}, n).value(), scalar)));
			Times times;
			auto out = s.run({dir / "volume.spv"}, data, 5uz * n, n, &times);
			double storage{}, algorithm{}, display{};
			for (unsigned i = 0; i < n; ++i)
			{
				std::array p{positions[3uz * i], positions[3uz * i + 1], positions[3uz * i + 2]};
				auto reference = [&](const auto& vertices)
				{
					double y{};
					for (unsigned j = 0; j < 8; ++j)
					{
						double weight = 1;
						for (unsigned k = 0; k < 3; ++k)
							weight *= ((j >> k) & 1) ? p[k] : 1. - p[k];
						y += weight * vertices[j];
					}
					return y;
				};
				double ref = reference(actual), original = reference(raw);
				auto get = [&](unsigned k)
				{
					return std::bit_cast<float>(out[5uz * i + k]);
				};
				require(!status[i] && out[5uz * i + 4] == 0 && scalar(p) == values[i], "batch/volume status");
				auto flipped = GridWeights<float, 3>::prepare({axis, axis, axis}, {p[2], p[1], p[0]})
				                   .value()
				                   .apply(grid.permute<2, 1, 0>());
				require(flipped && std::abs(flipped->value - ref) < 3.e-7, "axis permutation");
				const std::string name = bf ? "volume-bf16" : "volume-f16";
				s.check({name, "quantized", Rule::numeric, 3e-7, 0}, i, values[i], get(0), ref);
				storage = std::max(storage, std::abs(ref - original));
				algorithm = std::max({algorithm, std::abs(ref - values[i]), std::abs(ref - get(0))});
				float y = values[i];
				auto rgb =
					graphics::to_srgb(graphics::LinearRgb<float>::make(linalg::make_vec(y, y * .5f, 1 - y)).value())
						.channels();
				for (unsigned k = 0; k < 3; ++k)
				{
					auto encode = [&](double v)
					{
						double a = k == 0 ? v : k == 1 ? v / 2 : 1 - v;
						return a <= .0031308 ? 12.92 * a : 1.055 * std::pow(a, 1 / 2.4) - .055;
					};
					s.check({name + "-color", "sRGB", Rule::numeric, 2e-6, 0}, 3uz * i + k, rgb[k], get(k + 1),
					        encode(ref));
					display = std::max(display, std::abs(get(k + 1) - encode(original)));
				}
			}
			require(storage <= (bf ? .002 : .00025) && display <= (bf ? .005 : .0007), "volume error");
			std::cout << "volume-error\t" << dir.filename().string() << '\t' << n << '\t' << (bf ? "BF16" : "F16")
			          << '\t' << storage << '\t' << algorithm << '\t' << display << '\t' << 4 * data.size() << '\t'
			          << 4 * out.size() << '\t' << times.upload << '\t' << times.read << '\t' << times.exchange << '\n';
		}
	} // namespace
	void foundation_cases(Suite& s)
	{
		for (auto kind : {"source", "ir"})
		{
			auto dir = s.root / "precise-column" / kind;
			for (auto n : counts)
			{
				kernels(s, dir, n);
				volume<numbers::F16>(s, dir, n);
				volume<numbers::BF16>(s, dir, n);
			}
		}
	}
} // namespace gpu_tests
