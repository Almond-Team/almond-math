#include "cases/philox.hpp"
#include "cases/sobol.hpp"

namespace almond::math::tests
{
	using namespace sampling;
	auto stream_ids() -> bool;
	static_assert(open_unit_interval(0) == 0x1p-24f && open_unit_interval(~0u) == 1.f - 0x1p-24f);
	static_assert(unit_interval(0) == 0 && unit_interval(~0u) == 1.f - 0x1p-24f);
	static_assert(contains_range(0, 1ull << 32) && !contains_range(1, 1ull << 32) && !contains_range(~0u, 2));
	static_assert(uniform_below({}, {}, 0, 1) == std::unexpected(DrawError::invalid_bound));
	static_assert(uniform_below({}, {}, 1, 1)->value == 0 &&
	              uniform_below({}, {}, 7, 0) == std::unexpected(DrawError::exhausted));
	static_assert(uniform_below({}, {0, 0, 0, ~0u}, 1, 2) == std::unexpected(DrawError::range_overflow));
	static_assert(uniform_below({}, {}, 0x80000001u, 2) == std::unexpected(DrawError::exhausted));
	static_assert(uniform_below({}, {}, 0x80000001u, 3)->attempts == 3);
	static_assert(uniform_below({}, {}, 0x80000001u, 3)->value == 0x5d2fc513u);

	auto philox_controls() -> bool
	{
		constexpr std::array ids{0u, 19u, ~0u};
		constexpr std::array expected{Block{0x3ef9d942u, 0xb70ac8dau, 0xe1229703u, 0x8139d0aeu},
		                              Block{0x7a8152d1u, 0xfe22ce3au, 0x1836b4cau, 0xfdcc8f7au},
		                              Block{0xe420ff0bu, 0x234b831au, 0x38dee8aeu, 0xe9865ae9u}};
		for (std::size_t n = ids.size(); n > 0; --n)
		{
			const auto i = n - 1;
			const auto block = philox_block({123456789u, 2u}, {ids[i], 7u, 4u, 0u});
			if (block != expected[i])
				return false;
		}
		if (!stream_ids())
			return false;
		for (Word d = 0; d < 32; ++d)
		{
			std::array<bool, 256> seen{};
			if (scrambled_sobol(0, d, {17, 0}) == scrambled_sobol(0, d, {17, 1}))
				return false;
			for (Word n = 0; n < 256; ++n)
			{
				const Word i = (n * 151u) % 256;
				const auto bin = *scrambled_sobol(i, d, {17, 0}) >> 24;
				if (seen[bin] || (d < 2 && sobol_word(i, d) != sobol_words(i)[d]))
					return false;
				seen[bin] = true;
			}
		}
		constexpr Block last{0xa6e3d81bu, 0xd30491a5u, 0xb2ed4087u, 0x968458e4u};
		if (philox_block({~0u, ~0u}, {~0u, ~0u, ~0u, ~0u}) != last)
			return false;
		for (auto bound : {1u, 2u, 3u, 17u, 299u, ~0u, 0x80000001u})
			for (Word i = 0; i < 2048; ++i)
			{
				const auto choice = uniform_below({}, {i, 0, 0, 0}, bound, 64);
				if (!choice || choice->value >= bound)
					return false;
				const std::uint64_t total = std::uint64_t{1} << 32;
				for (Word j = 0; j < choice->attempts; ++j)
				{
					const auto w = philox_word({}, {i, 0, 0, j});
					if (j + 1 < choice->attempts ? w >= total % bound : w < total % bound || choice->value != w % bound)
						return false;
				}
			}
		return philox_word({}, {0, 0, 1, 0}) == cases::philox_vectors[0].expected[1];
	}
} // namespace almond::math::tests
