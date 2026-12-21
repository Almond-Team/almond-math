#pragma once

#include "../cases/sobol.hpp"
#include "suite.hpp"

namespace gpu_tests
{
	inline void sobol_cases(Suite& s, const Path& dir)
	{
		using namespace almond::math::sampling;
		Words input;
		for (auto r : {0u, 1u})
			for (auto i : {0u, ~0u, 3u, 1u, 0x80000000u, 7u, 19u, 4u, 2u})
				for (Word d = 0; d <= 32; ++d)
					input.insert(input.end(), {i, d, r});
		const auto count = static_cast<unsigned>(input.size() / 3);
		auto output = s.run({dir / "sobol.spv"}, input, count * 4, count);
		for (unsigned j = 0; j < count; ++j)
		{
			const auto i = input[3 * j], d = input[3 * j + 1], r = input[3 * j + 2];
			const auto cpu = sobol_word(i, d);
			const auto shifted = scrambled_sobol(i, d, {17, r});
			const Word status = d == 32 ? 8u : 0u;
			s.check({"sobol-status", "joe-kuo-32", Rule::category}, j, cpu ? 0 : 8, output[j * 4 + 1], status);
			s.check({"scramble-status", "joe-kuo-32", Rule::category}, j, shifted ? 0 : 8, output[j * 4 + 3], status);
			if (!cpu || !shifted)
				continue;
			auto ref = *cpu;
			for (std::size_t row = 0; row < sobol_indices.size(); ++row)
				for (std::size_t axis = 0; axis < sobol_axes.size(); ++axis)
					if (i == sobol_indices[row] && d == sobol_axes[axis])
						ref = sobol_kat[row][axis];
			s.check({"sobol-word", "joe-kuo-32", Rule::bits}, j, *cpu, output[4 * j], ref);
			s.check({"sobol-shift", "joe-kuo-32", Rule::bits}, j, *shifted, output[4 * j + 2], *shifted);
		}
	}
} // namespace gpu_tests
