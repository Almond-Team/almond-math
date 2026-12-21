#pragma once
#include "almond/math/markov/step.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	inline void markov_cases(Suite& s, const Path& dir)
	{
		constexpr unsigned n = 129;
		std::array<std::array<unsigned, 6>, n> ref{};
		unsigned total = 0;
		for (unsigned j = 0; j < n; j++)
		{
			almond::math::markov::Binary c{j, 0, j % 2};
			auto& row = ref[j];
			for (unsigned k = 0; k < 2048; k++)
			{
				row[3] += c.advance({123456789, 3}, 1, 2).value();
				row[4] = row[4] * 31 + c.value;
				if (k >= 128)
					row[2] += c.value;
			}
			row[0] = c.step;
			row[1] = c.value;
			total += row[2];
			require(row[3] > 2048);
		}
		require(std::abs(double(total) / (n * 1920) - 1. / 3) < .015, "stationary mean");
		for (auto width : {32u, 64u})
		{
			Words input;
			for (unsigned i = 0; i < n; ++i)
			{
				auto j = width == 32 ? n - i - 1 : i;
				input.insert(input.end(), {j, 0, j % 2});
			}
			auto out = s.run({dir / (width == 32 ? "markov32.spv" : "markov.spv"), width}, input, n * 6, n);
			for (unsigned i = 0; i < n; i++)
				for (unsigned k = 0; k < 6; k++)
				{
					auto expected = ref[width == 32 ? n - i - 1 : i][k];
					s.check({"markov-chain", "decision", Rule::category}, 6 * i + k, expected, out[6 * i + k],
					        expected);
				}
		}
	}
} // namespace gpu_tests
