#pragma once

#include "almond/math/statistics/histogram.hpp"
#include "almond/math/statistics/moments.hpp"
#include "suite.hpp"

namespace gpu_tests
{
	inline void statistics_cases(Suite& s, const Path& dir)
	{
		using namespace almond::math::statistics;
		constexpr std::array edges{0., 1., 3.};
		constexpr std::array values{-1.f, 0.f, .5f, 1.f, 2.f, 3.f, 4.f, 2.5f};
		constexpr unsigned count = 67;
		Words input{0, std::bit_cast<unsigned>(1.f), std::bit_cast<unsigned>(3.f)};
		for (unsigned i = 0; i < count; ++i)
			for (unsigned j = 0; j < 8; ++j)
				input.push_back(std::bit_cast<unsigned>(i == count - 1 ? std::numeric_limits<float>::quiet_NaN() :
				                                                         values[(j + i) % 8]));
		const auto output = s.run({dir / "statistics.spv"}, input, count * 10, count);
		for (unsigned i = 0; i < count; ++i)
		{
			const auto offset = i * 10;
			require(output[offset + 8] == 8 && output[offset + 9] == (i == count - 1 ? 1u : 0u));
			if (i == count - 1)
				continue;
			const auto edge = (i & 1) ? RightEdge::include : RightEdge::exclude;
			auto bins = *Histogram::make(edges, edge);
			Moments<> cpu;
			for (unsigned j = 0; j < 8; ++j)
			{
				const auto x = values[(j + i) % 8];
				require(bins.add(x) && cpu.add(x));
			}
			const std::array counts{bins.below(), bins.bins()[0], bins.bins()[1], bins.above(), cpu.count()};
			const std::array ref{1u, 2u, (i & 1) ? 4u : 3u, (i & 1) ? 1u : 2u, 8u};
			for (unsigned j = 0; j < 5; ++j)
				s.check({"histogram", "partials", Rule::category}, 5 * i + j, static_cast<double>(counts[j]),
				        output[offset + j], ref[j]);
			require(output[offset + 7] == 0);
			s.check({"partial-mean", "Welford"}, i, (*cpu.mean())[0], std::bit_cast<float>(output[offset + 5]), 1.5);
			s.check({"partial-m2", "Welford"}, i, cpu.central_sum()(0, 0), std::bit_cast<float>(output[offset + 6]),
			        19.5);
		}
	}
} // namespace gpu_tests
