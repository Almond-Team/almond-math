#include "almond/math/sampling.hpp"
#include "cases/blue_tile.hpp"

namespace almond::math::tests
{
	namespace
	{
		using namespace sampling;
		// Exact v1 results for coincident streams. A new counter profile must never replace v1 silently.
		constexpr auto coincident_streams() -> bool
		{
			constexpr std::array steps{0u, 1u, 7u, 128u, 255u, ~0u};
			constexpr std::array expected{0x3eb320cau, 0x0d3bdc06u, 0x53d9983fu, 0xb1a43690u, 0x3a68164cu, 0xd2aaf7d4u};
			for (std::size_t i = 0; i < steps.size(); ++i)
			{
				const auto t = steps[i];
				if (sample_word({0, 195, t, 0}) != expected[i])
					return false;
				for (auto d : {0u, 1u, 10u, ~0u})
					if (sample_word({0, 195, t, d}) != sample_word({0, 2362, t ^ 135u, d}))
						return false;
			}
			return true;
		}
		static_assert(coincident_streams());
		static_assert(sample_word({}) == 0x37dd7702u && sample_word({1, 2, 3, 4}) == 0x7b36e50fu &&
		              sample_word({~0u, ~0u, ~0u, ~0u}) == 0x839cde85u);
		static_assert(*hammersley(5, 8) == std::array{.625f, .625f} &&
		              halton3(5) == std::array{.625f, 7.f / 9, 1.f / 25});
		static_assert(sobol_words(3) == std::array{0x40000000u, 0xc0000000u});
	} // namespace
	auto sampling_v1() -> bool
	{
		const auto tile = cases::blue_tile();
		for (unsigned j = 0; j < 256; ++j)
		{
			const auto v = blue_noise(tile, {16, 16, 1}, {16 + j % 16, 32 + j / 16, 5});
			if (!v || *v != (static_cast<float>(tile[j]) + .5f) / 256.f)
				return false;
		}
		return true;
	}
} // namespace almond::math::tests
