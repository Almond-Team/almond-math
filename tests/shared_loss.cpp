#include "../examples/camera_loss.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	auto shared_loss() -> bool
	{
		namespace loss = examples::camera_loss;
		auto plan = loss::prepare(), fresh = loss::prepare(), forced = loss::prepare();
		auto raw = loss::prepare(calculus::reverse::Optimization::none);
		raw.set_budget(raw.cache_bytes());
		auto r = plan.optimization_report();
		if (r.recorded != raw.optimization_report().forward || r.identities != 2 * loss::count ||
		    r.shared != loss::count - 1 || r.forward >= r.recorded || r.backward >= r.forward ||
		    plan.cache_bytes() >= raw.cache_bytes())
			return false;
		plan.set_budget(plan.cache_bytes());
		forced.set_budget(forced.cache_bytes(), calculus::reverse::CachePolicy::incremental);
		auto x = loss::inputs();
		auto baseline = loss::analytical(x);
		calculus::reverse::Workspace<double> workspace;
		if (loss::error(baseline, loss::reverse(plan, x)) > 1.e-10)
			return false;
		for (std::size_t n : {0, 3, 26, 256, 257})
		{
			auto changed = x;
			loss::update(changed, n, 0.125);
			auto expected = loss::analytical(changed);
			if (!(loss::error(baseline, loss::reverse(forced, x, workspace)) < 1.e-10))
				return false;
			if (!(loss::error(baseline, loss::reverse(raw, x)) < 1.e-10))
				return false;
			auto plain_before = raw.statistics();
			auto plain = loss::reverse(raw, changed);
			auto before = plan.statistics();
			auto g = loss::reverse(plan, changed);
			auto after = plan.statistics();
			auto work = after.evaluations - before.evaluations;
			if (!(loss::error(plain, g) < 1.e-10) || work + after.hits - before.hits != r.forward ||
			    g.backward != r.backward ||
			    work + g.backward >= raw.statistics().evaluations - plain_before.evaluations + plain.backward)
				return false;
			if (!(loss::error(expected, g) < 1.e-10 &&
			      loss::error(expected, loss::reverse(forced, changed, workspace)) < 1.e-10 &&
			      loss::error(expected, loss::reverse(fresh, changed)) < 1.e-10 &&
			      loss::error(expected, loss::forward<1>(changed)) < 1.e-10 &&
			      loss::error(expected, loss::forward<4>(changed)) < 1.e-10))
				return false;
			// Four shared intrinsics reach all observations, just like a dense point update.
			if (forced.statistics().bypasses || after.bypasses - before.bypasses != std::size_t(n >= loss::count) ||
			    (n < loss::count && after.hits == before.hits))
				return false;
			if (n == 0 ? after.evaluations != before.evaluations : after.evaluations <= before.evaluations)
				return false;
			if (!(loss::error(baseline, loss::reverse(plan, x)) < 1.e-10))
				return false;
		}
		return true;
	}
} // namespace almond::math::tests
