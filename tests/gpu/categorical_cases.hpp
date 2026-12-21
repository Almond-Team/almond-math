#pragma once

#include "almond/math/probability/categorical_table.hpp"
#include "suite.hpp"

namespace gpu_tests
{
	inline void categorical_cases(Suite& s, const Path& dir)
	{
		using almond::math::probability::CategoricalTable;
		const auto run = [&](std::span<const double> weights)
		{
			const auto table = CategoricalTable::make({1, 1}, weights);
			require(table.has_value());
			const auto size = static_cast<unsigned>(weights.size());
			Words input{size};
			Words coins{0u, ~0u, 0x3fffffffu, 0x40000000u};
			for (auto& bin : table->bins())
			{
				input.insert(input.end(), bin.begin(), bin.end());
				for (auto cutoff : {bin[0], bin[1]})
					coins.insert(coins.end(), {cutoff - 1, cutoff, cutoff + 1});
			}
			for (auto u : coins)
				for (unsigned j = 0; j <= size; ++j)
					input.insert(input.end(), {u, j});
			const auto n = static_cast<unsigned>(coins.size()) * (size + 1);
			const auto out = s.run({dir / "categorical.spv"}, input, 4 * n, n);
			for (unsigned i = 0; i < n; ++i)
			{
				const auto word = coins[i / (size + 1)];
				const auto column = i % (size + 1);
				const auto c = table->select_cdf(word), a = table->select_alias(column, word);
				require(c.has_value());
				s.check({"integer-cdf", "cutoff", Rule::category}, i, *c, out[4 * i], *c);
				s.check({"integer-alias", "cutoff", Rule::category}, i, a.value_or(0), out[4 * i + 2], a.value_or(0));
				require(out[4 * i + 1] == 0 && out[4 * i + 3] == (column == size ? 8u : 0u));
			}
		};
		run(std::array{0., 1., 0., 3.});
		run(std::array{1., 2., 4., 0., 3.});
		run(std::array{3., 0.});
	}
} // namespace gpu_tests
