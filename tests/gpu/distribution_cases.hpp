#pragma once

#include <numeric>

#include "../cases/distributions.hpp"
#include "suite.hpp"

namespace gpu_tests
{
	inline void distribution_cases(Suite& s, const Path& dir)
	{
		namespace d = almond::math::tests::cases::distributions;
		Words ids(d::size + 3);
		std::iota(ids.begin(), ids.end(), 0u);
		const auto out = s.run({dir / "distributions.spv"}, ids, ids.size() * 6, static_cast<unsigned>(ids.size()));
		const auto laws = d::laws();
		d::Summary cpu, gpu;
		std::array<double, 3> worst{};
		std::array<unsigned, 3> index{};
		for (unsigned i = 0; i < ids.size(); ++i)
			for (unsigned k = 0; k < 3; ++k)
			{
				require(out[6 * i + k + 3] == (i < d::size ? 0u : 2u));
				if (i >= d::size)
					continue;
				const auto expected = d::sample(laws, k, i);
				require(expected.has_value());
				const auto observed = std::bit_cast<float>(out[6 * i + k]);
				cpu.add(k, expected->value);
				gpu.add(k, observed);
				const auto error = std::abs(observed - expected->value) / (2e-6 + 2e-5 * std::abs(expected->value));
				require(std::isfinite(error));
				if (error > worst[k])
				{
					worst[k] = error;
					index[k] = i;
				}
			}
		for (unsigned k = 0; k < 3; ++k)
		{
			const auto i = index[k];
			const auto ref = d::sample(laws, k, i)->value;
			s.check({"distribution-max", "normal,lognormal,exponential"}, i * 3 + k, ref,
			        std::bit_cast<float>(out[6 * i + k]), ref);
			for (unsigned j = 0; j < 3; ++j)
				s.check(
					{"distribution-cdf", "16x4096", Rule::statistic, std::sqrt(std::log(36 / .001) / (2 * d::size))},
					k * 3 + j, double(cpu.counts[k][j]) / d::size, double(gpu.counts[k][j]) / d::size, d::levels[j]);
		}
		require(cpu.valid() && gpu.valid());
	}
} // namespace gpu_tests
