#include "cases/numerical_cost.hpp"

auto numerical_cost() -> bool
{
	using namespace almond::math::tests::numerical;
	static_assert(std::is_empty_v<Unobserved>);
	static_assert(squared_norm(samples) == 10.);
	Counts tracked;
	Workspace memory{tracked};
	auto* a = memory.allocate(16);
	auto* b = memory.allocate(8);
	memory.deallocate(a, 16);
	const bool live = tracked.live == 8;
	memory.deallocate(b, 8);
	return live && tracked.live == 0 && tracked.peak == 24 && tracked.allocations == 2 && valid(observe());
}
