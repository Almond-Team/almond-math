#include <numeric>

#include "almond/math/gpu/packing.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	namespace
	{
		using namespace almond::math::gpu;
		using enum Normalization;
		auto expanded(unsigned h) -> float
		{
			auto m = h % 1024, e = h / 1024 % 32;
			if (e == 31 && m)
				return std::numeric_limits<float>::quiet_NaN();
			float value = e == 31 ? std::numeric_limits<float>::infinity() :
			                        std::ldexp(float(e ? 1024 + m : m), e ? int(e) - 25 : -24);
			return h >= 32768 ? -value : value;
		}
		auto canonical(unsigned h) -> unsigned
		{
			return (h & 0x7fff) > 0x7c00 ? 0x7e00 : h;
		}
		using Four = std::array<float, 4>;
		auto normalized(Four v, unsigned bits, bool sign) -> unsigned
		{
			const auto mask = (1u << bits) - 1;
			unsigned word = 0;
			for (unsigned i = 0; i < 32 / bits; ++i)
			{
				double x = std::clamp<double>(v[i], sign ? -1. : 0., 1.);
				const auto q = std::lrint(x * (sign ? mask / 2 : mask));
				word |= (static_cast<unsigned>(q) & mask) << (i * bits);
			}
			return word;
		}
	} // namespace
	void packing_cases(Suite& s)
	{
		Words codes(65536);
		for (unsigned i = 0; i < codes.size(); ++i)
			codes[i] = i | ((65535 - i) << 16);
		const auto inf = std::numeric_limits<float>::infinity();
		std::vector<Four> rows{{1, 0, 0, 1},
		                       {0, 1, 0, 0},
		                       {0, 0, 1, 0},
		                       {-1, 0, 0, 0},
		                       {0, -1, 0, 0},
		                       {0, 0, -1, 0},
		                       {.5f, -.5f, 1.5f, -2.f},
		                       {0, 0, 0, 0},
		                       {inf, 1, 0, 0},
		                       {std::numeric_limits<float>::quiet_NaN(), 0, 1, 0}};
		for (int y = -32; y <= 32; ++y)
			for (int x = -32; x <= 32; ++x)
				for (float z : {-1.f, -1e-6f, 1e-6f, 1.f})
					rows.push_back({static_cast<float>(x) / 32.f, static_cast<float>(y) / 32.f, z, .5f});
		// Each transition has a known lower, tie and upper result.
		std::vector<unsigned> boundaries;
		for (auto [mid, low] : std::array<std::pair<float, unsigned>, 4>{
				 {{0x1p-25f, 0}, {0x1.ffcp-15f, 1023}, {1.f + 0x1p-11f, 0x3c00}, {65520.f, 0x7bff}}})
		{
			for (float x : {std::nextafter(mid, 0.f), mid, std::nextafter(mid, inf)})
			{
				const auto code = low + unsigned(x > mid || (x == mid && (low & 1)));
				rows.push_back({x, -x, 1, 0});
				boundaries.push_back(code | ((code | 0x8000u) << 16));
			}
		}
		Words input;
		for (auto row : rows)
			for (float x : row)
				input.push_back(std::bit_cast<unsigned>(x));
		for (auto kind : {"source", "ir"})
		{
			auto dir = s.root / "precise-column" / kind;
			const auto half = s.run({dir / "half.spv"}, codes, codes.size() * 3, 65536);
			for (unsigned i = 0; i < codes.size(); ++i)
			{
				auto pair = unpack_half2x16(codes[i]);
				const auto word = canonical(i) | (canonical(65535 - i) << 16);
				require(pack_half2x16(pair) == word && half[3uz * i] == word, "half round trip " + std::to_string(i));
				for (unsigned k = 0; k < 2; ++k)
				{
					float ref = expanded(k ? 65535 - i : i);
					const auto gpu = half[3 * i + 1 + k];
					require(std::isnan(ref) ?
					            std::isnan(pair[k]) && std::isnan(std::bit_cast<float>(gpu)) :
					            std::bit_cast<unsigned>(pair[k]) == gpu && std::bit_cast<unsigned>(ref) == gpu,
					        "expand " + std::to_string(i));
				}
			}
			s.check({"half", "all codes both lanes", Rule::bits}, 65536, 0, 0, 0);
			const auto out = s.run({dir / "packing.spv"}, input, 16 * rows.size(), static_cast<unsigned>(rows.size()));
			double worst_cpu = 0, worst_gpu = 0;
			for (std::size_t i = 0; i < rows.size(); ++i)
			{
				auto w = [&](unsigned j)
				{
					return out.at(i * 16 + j);
				};
				auto f = [&](unsigned j)
				{
					return std::bit_cast<float>(w(j));
				};
				auto row = rows[i];
				auto vec = almond::math::linalg::make_vec(row[0], row[1], row[2]);
				auto code = pack_oct(vec);
				if (!std::isfinite(row[0]))
				{
					require(!pack_normalized(row, unorm) && !code && w(4) == 1 && w(5) == 1 && w(7) == 1);
					continue;
				}
				const std::array pair{row[0], row[1]};
				for (unsigned j = 0; j < 4; ++j)
				{
					auto mode = j % 2 ? snorm : unorm;
					auto cpu = j < 2 ? pack_normalized(row, mode) : pack_normalized(pair, mode);
					auto ref = normalized(row, j < 2 ? 8 : 16, j % 2);
					require(cpu == ref && w(j) == ref, "normalized " + std::to_string(i) + "/" + std::to_string(j));
				}
				require(f(12) == -1 && f(13) == -1 && f(14) == -1 && f(15) == -1);
				if (i >= rows.size() - boundaries.size())
					s.check({"half", "ties", Rule::bits}, i, pack_half2x16(pair), w(6),
					        boundaries[i + boundaries.size() - rows.size()]);
				if (i == 7)
				{
					require(!code && w(7) == 3);
					continue;
				}
				require(code && w(7) == 0);
				Direction ref{row[0], row[1], row[2]};
				auto cpu = unpack_oct(*code);
				const auto a = angle(ref, {cpu[0], cpu[1], cpu[2]}), b = angle(ref, {f(9), f(10), f(11)});
				require(a <= .0002 && b <= .0002 && std::abs(std::hypot(f(9), f(10), f(11)) - 1) < 2e-5,
				        "oct " + std::to_string(i));
				worst_cpu = std::max(worst_cpu, a);
				worst_gpu = std::max(worst_gpu, b);
			}
			require(unpack_normalized<4>(0x80818081, snorm)[1] == -1 &&
			        unpack_normalized<2>(0x80018000, snorm)[0] == -1);
			s.check({"oct", "65x65x4+axes", Rule::angle, .0002}, rows.size(), worst_cpu, worst_gpu, 0);
		}
	}
} // namespace gpu_tests
