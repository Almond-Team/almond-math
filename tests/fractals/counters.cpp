#include <algorithm>
#include <array>
#include <memory_resource>

#include "../../benchmarks/fractals/counters.hpp"
#include "almond/math/fractals.hpp"
#include "cases.hpp"
namespace almond::math::tests
{
	auto fractal_counters() -> bool
	{
		measure::Resource memory;
		std::pmr::polymorphic_allocator<double> allocator(&memory);
		auto* input = allocator.allocate(32);
		std::fill_n(input, 32, -2.);
		const auto prepare = memory.stage;
		memory.next();
		for (std::size_t i = 0; i < 32; ++i)
			input[i] = dynamics::iterate(0., input[i], 4,
			                             [&](double z, double c, dynamics::StepIndex n)
			                             {
											 ++memory.stage.steps;
											 return fractals::Quadratic{}(z, c, n);
										 });
		const auto call = memory.stage;
		memory.next();
		auto* output = allocator.allocate(32);
		std::ranges::copy_n(input, 32, output);
		memory.stage.copies += 32;
		const bool correct = std::all_of(output, output + 32,
		                                 [](double v)
		                                 {
											 return v == 2.;
										 });
		allocator.deallocate(input, 32);
		allocator.deallocate(output, 32);
		return correct && prepare.allocations == 1 && prepare.requested == 256 && prepare.peak == 256 &&
		       call.allocations == 0 && call.peak == 256 && call.steps == 128 && call.copies == 0 &&
		       memory.stage.copies == 32 && memory.stage.allocations == 1 && memory.stage.peak == 512 &&
		       memory.live() == 0;
	}
} // namespace almond::math::tests
