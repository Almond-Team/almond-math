#include "../examples/camera_loss.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	auto shared_loss() -> bool
	{
		namespace loss = examples::camera_loss;
		auto plan = loss::prepare(), fresh = loss::prepare();
		plan.set_budget(1 << 20);
		auto x = loss::inputs();
		auto baseline = loss::analytical(x);
		if (loss::error(baseline, loss::reverse(plan, x)) > 1.e-10)
			return false;
		for (std::size_t n : {0, 3, 26, 256, 257})
		{
			auto changed = x;
			loss::update(changed, n, 0.125);
			auto expected = loss::analytical(changed);
			auto before = plan.statistics();
			auto g = loss::reverse(plan, changed);
			auto after = plan.statistics();
			if (!(loss::error(expected, g) < 1.e-10 && loss::error(expected, loss::reverse(fresh, changed)) < 1.e-10 &&
			      loss::error(expected, loss::forward<1>(changed)) < 1.e-10 &&
			      loss::error(expected, loss::forward<4>(changed)) < 1.e-10))
				return false;
			if (n == 0 ? after.evaluations != before.evaluations : after.evaluations <= before.evaluations)
				return false;
			if (!(loss::error(baseline, loss::reverse(plan, x)) < 1.e-10))
				return false;
		}
		return true;
	}
} // namespace almond::math::tests
