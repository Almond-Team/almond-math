#pragma once
#include <memory_resource>

#include "../../tests/cases/numerical_cost.hpp"

namespace spectral_controls
{
	namespace cost = almond::math::tests::numerical;
	struct Receipt
	{
		cost::Counts setup, first, repeat;
		bool verified{};
	};

	// Accounting is separate from the timed calls. Only memory owned by the plan is routed here.
	template <typename Case>
	auto observe() -> Receipt
	{
		cost::Counts counters;
		cost::Workspace resource(counters);
		Receipt receipt;
		{
			auto plan = Case::prepare(resource);
			receipt.setup = counters;
			auto run = [&]
			{
				const auto before = counters;
				const auto value = Case::run(plan, &counters);
				cost::Counts delta{};
				delta.calls = counters.calls - before.calls;
				delta.allocations = counters.allocations - before.allocations;
				delta.bytes = counters.bytes - before.bytes;
				delta.live = counters.live;
				delta.peak = counters.peak;
				return std::pair{delta, value};
			};
			const auto first = run();
			const bool first_correct = Case::correct(first.second);
			const auto repeat = run();
			receipt.first = first.first;
			receipt.repeat = repeat.first;
			constexpr auto setup_allocations = []
			{
				if constexpr (requires { Case::setup_allocations; })
					return Case::setup_allocations;
				else
					return std::size_t{1};
			}();
			receipt.verified = first_correct && Case::correct(repeat.second) &&
			                   receipt.setup.allocations == setup_allocations &&
			                   receipt.setup.peak >= Case::required_bytes && receipt.first.calls == Case::calls &&
			                   receipt.repeat.calls == Case::calls && receipt.first.allocations == 0 &&
			                   receipt.repeat.allocations == 0;
		}
		receipt.verified = receipt.verified && counters.live == 0;
		return receipt;
	}
} // namespace spectral_controls
