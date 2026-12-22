#include <array>
#include <span>

#include "almond/math/batch/numeric.hpp"
#include "almond/math/dynamics.hpp"
#include "almond/math/fractals.hpp"
#include "almond/math/graph.hpp"
auto main() -> int
{
	using namespace almond::math;
	graph::Recorder recorder;
	const auto c = recorder.input<float>("c");
	const auto out = recorder.apply<float>(
		"quadratic",
		[](float p)
		{
			return dynamics::iterate(0.f, p, 2, fractals::Quadratic{});
		},
		c);
	graph::Execution run{recorder.finish().value()};
	if (!run.set(c, 3.f))
		return 1;
	const std::array values{run.evaluate(out).value(), 4.f};
	std::array<float, 2> inverse{};
	const auto input = StridedSpan<const float>::make(std::span{values}, 2).value();
	const auto output = StridedSpan<float>::make(std::span{inverse}, 2).value();
	return batch::rsqrt(input, output) && values.front() == 12.f && inverse.front() > 0.288f &&
	               inverse.front() < 0.289f && inverse.back() == 0.5f ?
	           0 :
	           1;
}
