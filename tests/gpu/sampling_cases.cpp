#include <numbers>
#include <numeric>

#include "../cases/blue_tile.hpp"
#include "almond/math/sampling.hpp"
#include "area_cases.hpp"
#include "categorical_cases.hpp"
#include "distribution_cases.hpp"
#include "geometric_cases.hpp"
#include "mis_cases.hpp"
#include "philox_cases.hpp"
#include "sobol_cases.hpp"
#include "statistics_cases.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	namespace
	{
		using namespace almond::math::sampling;
		// Pascal's triangle modulo 2 gives the second direction word independently.
		auto sobol_ref(unsigned index) -> std::array<unsigned, 2>
		{
			std::array<unsigned, 2> r{};
			const auto gray = index ^ (index / 2);
			for (unsigned j = 0; j < 32; ++j)
				if (gray & (1u << j))
				{
					r[0] ^= 1u << (31 - j);
					for (unsigned k = 0; k <= j; ++k)
						if ((j & k) == k)
							r[1] ^= 1u << (31 - k);
				}
			return r;
		}
		auto low_frequency(const std::array<std::uint8_t, 256>& values) -> double
		{
			double low = 0, total = 0;
			for (auto byte : values)
				total += (byte - 127.5) * (byte - 127.5);
			for (int u = -2; u <= 2; ++u)
				for (int v = -2; v <= 2; ++v)
					if (u * u + v * v > 0 && u * u + v * v <= 4)
					{
						double x = 0, y = 0;
						for (int j = 0; j < 256; ++j)
						{
							double phase = 2 * std::numbers::pi * (u * (j % 16) + v * (j / 16)) / 16;
							x += (values[j] - 127.5) * std::cos(phase);
							y += (values[j] - 127.5) * std::sin(phase);
						}
						low += x * x + y * y;
					}
			return low / (256 * total);
		}
		void samples(Suite& s, const Path& dir, Words indices, unsigned group, bool distribution)
		{
			const auto n = static_cast<unsigned>(indices.size());
			const auto out =
				s.run({dir / (group == 32 ? "samples32.spv" : "samples.spv"), group}, indices, n * 12uz, n);
			constexpr std::array expected{0x37dd7702u, 0x7b36e50fu, 0x839cde85u};
			constexpr std::array keys{Key{}, Key{1, 2, 3, 4}, Key{~0u, ~0u, ~0u, ~0u}};
			for (unsigned i = 0; i < 3; ++i)
				s.check({"hash32-v1", "control", Rule::bits}, i, sample_word(keys[i]), out[i * 12 + 10], expected[i]);
			std::array<unsigned, 256> histogram{};
			double sum = 0;
			for (unsigned i = 0; i < n; ++i)
			{
				unsigned index = indices[i];
				auto w = [&](unsigned j)
				{
					return out.at(i * 12 + j);
				};
				auto f = [&](unsigned j)
				{
					return std::bit_cast<float>(w(j));
				};
				auto h = sample_word({0, index, 0, 0});
				require(h == w(0) && unit_interval(h) == f(1) && unit_interval(index) == f(11),
				        "key " + std::to_string(index));
				++histogram[h >> 24];
				sum += f(1);
				auto sobol = sobol_words(index);
				require(sobol == sobol_ref(index) && sobol[0] == w(2) && sobol[1] == w(3), "Sobol");
				auto halton = halton3(index);
				for (unsigned k = 0; k < 3; ++k)
					require(f(4 + k) >= 0 && f(4 + k) < 1 && std::abs(f(4 + k) - halton[k]) < 2e-6f, "Halton");
				auto point = hammersley(index, n);
				if (point)
					require(w(9) == 0 && f(7) == point->front() && f(8) == point->back(), "Hammersley");
				else
					require(w(9) == 2);
			}
			if (distribution)
			{
				double chi = 0;
				for (auto h : histogram)
					chi += (h - 256.) * (h - 256.) / 256.;
				s.check({"sample-mean", "(0,i,0,0)", Rule::statistic, .01}, n, sum / n, sum / n, .5);
				s.check({"sample-chi2", "256 bins", Rule::statistic, 350}, n, chi, chi, 0);
			}
		}
	} // namespace
	void sampling_cases(Suite& s)
	{
		static_assert(unit_interval(~0u) == 1.f - 0x1p-24f && unit_interval(0) == 0);
		static_assert(halton3(2) == std::array{.25f, 2.f / 3, .4f} && sobol2(3) == std::array{.25f, .75f});
		static_assert(!radical_inverse(0, 1) && !hammersley(0, 0) && !hammersley(4, 4));
		const auto tile = blue_tile();
		const auto packed = std::bit_cast<std::array<unsigned, 64>>(tile);
		require(!blue_noise(std::span{tile}.first(29), {3, 5, 2}, {4, 7, 3}));
		for (auto kind : {"source", "ir"})
		{
			auto dir = s.root / "precise-column" / kind;
			area_cases(s, dir);
			categorical_cases(s, dir);
			distribution_cases(s, dir);
			geometric_cases(s, dir);
			mis_cases(s, dir);
			philox_cases(s, dir);
			sobol_cases(s, dir);
			statistics_cases(s, dir);
			Words indices(65536);
			std::iota(indices.begin(), indices.end(), 0);
			samples(s, dir, indices, 64, true);
			std::ranges::reverse(indices);
			samples(s, dir, indices, 32, true);
			samples(s, dir, {3, 0, 2, 1, 0xffffffu, 0x1000000u, 0x1000001u, 0x80000000u, UINT32_MAX}, 32, false);
			auto out = s.run({dir / "blue.spv"}, packed, 256uz * 8, 256);
			std::array<std::uint8_t, 256> actual{};
			std::array<unsigned, 256> histogram{};
			for (unsigned i = 0; i < 256; ++i)
			{
				unsigned j = i * 173 % 256;
				auto at = [&](unsigned k)
				{
					return std::bit_cast<float>(out[i * 8 + k]);
				};
				require(blue_noise(tile, {16, 16, 1}, {j % 16, j / 16, 0}) == at(0) &&
				        at(0) == (static_cast<float>(tile[j]) + .5f) / 256.f);
				require(blue_noise(tile, {3, 5, 2}, {1, 2, 1}) == at(1) &&
				        at(1) == (static_cast<float>(tile[22]) + .5f) / 256.f);
				require(out[i * 8 + 2] == 8 && out[i * 8 + 3] == 2 && out[i * 8 + 4] == 2 && out[i * 8 + 5] == 2);
				require(at(6) == .25f && at(7) == .5f);
				actual[j] = std::uint8_t(at(0) * 256);
				++histogram[actual[j]];
			}
			require(std::ranges::all_of(histogram,
			                            [](auto x)
			                            {
											return x == 1;
										}));
			s.check({"blue-noise", "16x16", Rule::statistic, 1e-12}, 256, low_frequency(tile), low_frequency(actual),
			        low_frequency(tile));
			indices.resize(64);
			auto variation = s.run({dir / "variation.spv"}, indices, 192, 64);
			for (unsigned i = 0; i < 64; ++i)
			{
				auto choice = sample_word({17, indices[i], 1, 2}) & 1;
				s.check({"variation", "key=17,i,1,2", Rule::category}, indices[i], choice, variation[i * 3uz], choice);
				for (unsigned k = 0; k < 2; ++k)
				{
					double v = k ? -.625 : 1.25;
					auto ref = choice ? v / (1.25 * 1.25 + .625 * .625) : std::sin(v);
					s.check({"variation-value", "affine"}, i * 2 + k, ref,
					        std::bit_cast<float>(variation[i * 3 + 1 + k]), ref);
				}
			}
		}
	}
} // namespace gpu_tests
