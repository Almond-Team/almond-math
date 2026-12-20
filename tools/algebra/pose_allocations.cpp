#include <cstdio>

#include "../../benchmarks/pose_plan.hpp"
#include "../calculus/allocation_probe.hpp"
auto main() -> int
{
	using namespace almond::math;
	auto fit = examples::pose_fit::fit();
	if (!fit)
		return 1;
	calls = 0;
	auto sample = examples::pose_fit::evaluate(fit->pose);
	if (!sample || !sample->pullback(linalg::euclidean_covector(sample->residual)))
		return 1;
	auto analytical = calls;
	calls = 0;
	benchmarks::PosePlan plan;
	auto record = calls;
	calls = 0;
	auto first = plan.run();
	auto initial = calls;
	calls = 0;
	for (int i = 0; i < 1000; ++i)
		if (plan.run() != first || plan.gradient[0] != -3.75)
			return 1;
	auto repeat = calls;
	std::printf("analytical=%zu record=%zu initial=%zu repeat1000=%zu forward=%zu backward=%zu\n", analytical, record,
	            initial, repeat, static_cast<std::size_t>(first.first), first.second);
	plan.program.set_budget(plan.program.cache_bytes());
	plan.run();
	calls = 0;
	for (int i = 0; i < 1000; ++i)
	{
		auto [f, b] = plan.run();
		if (f != 0 || b != first.second || plan.gradient[0] != -3.75)
			return 1;
	}
	auto cached = calls;
	std::printf("cached1000=%zu forward=0 backward=%zu\n", cached, first.second);
	return analytical != 0 || record == 0 || cached != 0;
}
