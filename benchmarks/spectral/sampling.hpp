#pragma once
#include <array>

#include "almond/math/probability/categorical.hpp"
#include "control.hpp"

namespace spectral_controls
{
	struct Sampling
	{
		using Table = almond::math::probability::CategoricalCdf;
		static constexpr std::size_t calls = 256;
		static constexpr std::size_t required_bytes = 4 * sizeof(double);
		static constexpr std::size_t model_flops = calls; // one scaling multiply per draw, comparisons excluded
		static auto prepare(std::pmr::memory_resource& resource) -> Table
		{
			return Table::make(std::array{0., 1., 0., 3.}, resource).value();
		}
		static auto run(const Table& plan, cost::Counts* counter = nullptr) -> std::size_t
		{
			std::size_t sum = 0;
			for (std::size_t i = 0; i < calls; ++i)
			{
				sum += plan.select(static_cast<double>(i) * (1. / calls)).value();
				if (counter)
					++counter->calls;
			}
			return sum;
		}
		static auto correct(std::size_t sum) -> bool
		{
			return sum == 64 + 192 * 3;
		}
	};
} // namespace spectral_controls
