#pragma once

#include "../cases/philox.hpp"
#include "suite.hpp"

namespace gpu_tests
{
	inline void philox_cases(Suite& s, const Path& dir)
	{
		using namespace almond::math::sampling;
		constexpr unsigned count = 67;
		constexpr std::array bounds{0u, 1u, 3u, 10u, 0x80000001u, ~0u};
		constexpr std::array limits{0u, 1u, 2u, 3u, 7u};
		for (auto group : {32u, 64u})
		{
			Words input;
			for (unsigned id = 0; id < count; ++id)
			{
				const auto i = group == 32 ? id : count - 1 - id;
				auto v = philox_vectors[i / 4 % 3];
				input.insert(input.end(), v.counter.begin(), v.counter.end());
				input.insert(input.end(), {v.key.seed, v.key.replicate, v.counter[2] * 4 + i % 4, i % 2 ? ~0u : 0u,
				                           bounds[i % bounds.size()], limits[i % limits.size()]});
			}
			const auto output =
				s.run({dir / (group == 32 ? "philox32.spv" : "philox.spv"), group}, input, input.size(), count);
			for (unsigned id = 0; id < count; ++id)
			{
				const auto i = group == 32 ? id : count - 1 - id;
				const auto v = philox_vectors[i / 4 % 3];
				const auto offset = id * 10;
				const Address at{v.counter[0], v.counter[1], input[offset + 6], v.counter[3]};
				const auto reference =
					(i / 4 % 3 == 1 ? Block{0xa6e3d81bu, 0xd30491a5u, 0xb2ed4087u, 0x968458e4u} : v.expected);
				const auto block = philox4x32_10(v.counter, v.key);
				for (unsigned j = 0; j < 4; ++j)
					s.check({"philox4x32-10", "Random123", Rule::bits}, i * 4 + j, block[j], output[offset + j],
					        v.expected[j]);
				s.check({"philox-address", "lane", Rule::bits}, i, philox_word(v.key, at), output[offset + 4],
				        reference[i % 4]);
				const Word endpoint = input[offset + 7];
				s.check({"philox-open", "endpoints", Rule::bits}, i, open_unit_interval(endpoint),
				        std::bit_cast<float>(output[offset + 5]), endpoint ? 1.f - 0x1p-24f : 0x1p-24f);
				s.check({"philox-closed-open", "endpoints", Rule::bits}, i, unit_interval(endpoint),
				        std::bit_cast<float>(output[offset + 6]), endpoint ? 1.f - 0x1p-24f : 0.f);
				const auto draw = uniform_below(v.key, at, input[offset + 8], input[offset + 9]);
				const std::array expected{draw ? draw->value : 0u, draw ? draw->attempts : 0u,
				                          draw ? 0u : static_cast<unsigned>(draw.error())};
				for (unsigned j = 0; j < 3; ++j)
					s.check({"philox-below", "retry", Rule::bits}, i * 3 + j, expected[j], output[offset + 7 + j],
					        expected[j]);
			}
		}
	}
} // namespace gpu_tests
