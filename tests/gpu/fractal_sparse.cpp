#include "almond/math/fractals/clifford.hpp"
#include "almond/math/ga/models.hpp"
#include "fractal_cases.hpp"

namespace gpu_tests
{
	void fractal_sparse(Suite& suite, const std::string& kind)
	{
		using namespace almond::math;
		constexpr unsigned count = 65;
		Words data(132 * count);
		std::array<std::array<float, 8>, count> cpu{};
		std::array<std::array<double, 8>, count> reference{};
		for (unsigned i = 0; i < count; ++i)
		{
			auto* p = data.data() + 132 * i;
			const bool square = i % 7 < 3;
			const unsigned n = std::array{2u, 4u, 8u, 2u, 3u, 4u, 8u}[i % 7];
			p[0] = 1;
			p[1] = p[2] = n;
			p[3] = 12;
			p[4] = 1;
			p[5] = !square;
			p[128] = 1000 + i;
			auto x = [&](unsigned k)
			{
				return float(int((13 * i + 7 * k) % 23) - 11) / 32;
			};
			for (unsigned k = 0; k < n; ++k)
			{
				p[120 + k] = std::bit_cast<unsigned>(x(k));
				p[8 + k] = std::bit_cast<unsigned>(x(k + 2));
			}
			if (square)
			{
				auto run = [&]<std::size_t... B>(std::index_sequence<B...>)
				{
					using Map = fractals::CliffordSquare<ga::Ega3<void>, float, B...>;
					typename Map::Value a{}, c{};
					constexpr std::array<unsigned, sizeof...(B)> blades{B...};
					for (unsigned k = 0; k < n; ++k)
					{
						p[112 + k] = blades[k];
						a.coefficients()[k] = x(k);
						c.coefficients()[k] = x(k + 2);
					}
					const auto y = Map{c}(a);
					for (unsigned k = 0; k < n; ++k)
					{
						cpu[i][k] = y.coefficients()[k];
						reference[i][k] = x(k + 2);
						for (unsigned r = 0; r < n; ++r)
							for (unsigned j = 0; j < n; ++j)
							{
								if ((blades[r] ^ blades[j]) != blades[k])
									continue;
								int sign = 1;
								for (unsigned u = 0; u < 3; ++u)
									for (unsigned v = 0; v < u; ++v)
										if ((blades[r] & (1u << u)) && (blades[j] & (1u << v)))
											sign = -sign;
								reference[i][k] += sign * double(x(r)) * x(j);
							}
					}
				};
				if (n == 2)
					run(std::index_sequence<0, 3>{});
				else if (n == 4)
					run(std::index_sequence<0, 3, 5, 6>{});
				else
					run(std::make_index_sequence<8>{});
			}
			else
			{
				for (unsigned k = 0; k < n; ++k)
				{
					for (unsigned j = 0; j < n; ++j)
						p[16 + 12 * k + j] = std::bit_cast<unsigned>(j == k ? .25f : j == (k + 1) % n ? -.5f : 0.f);
					cpu[i][k] = x(k + 2) + .25f * x(k) - .5f * x((k + 1) % n);
					reference[i][k] = x(k + 2) + .25 * x(k) - .5 * x((k + 1) % n);
				}
			}
		}
		const auto path = "precise-column/" + kind + "/fractal_sparse.spv";
		std::cout << "fractal\t" << path << "\t65\tcombined\n";
		auto out = suite.run({suite.root / path}, data, 10 * count, count);
		for (unsigned i = 0; i < count; ++i)
			for (unsigned k = 0; k < 10; ++k)
			{
				const auto id = "fractal-sparse-" + std::to_string(k), mode = kind + "/combined";
				const auto v = out[i * 10 + k];
				if (k >= 2 && k < 2 + data[132 * i + 1])
					suite.check({id, mode}, i, cpu[i][k - 2], std::bit_cast<float>(v), reference[i][k - 2]);
				else
				{
					unsigned expected = k == 0 ? 1000 + i : k == 1 ? 0u : 0x7fc0abcd;
					suite.check({id, mode, Rule::bits}, i, expected, v, expected);
				}
			}
	}
} // namespace gpu_tests
