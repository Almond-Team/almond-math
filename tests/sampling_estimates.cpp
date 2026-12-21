#include "almond/math/monte_carlo/designs.hpp"
#include "sampling_cases.hpp"
namespace almond::math::tests
{
	auto sampling_estimates() -> bool
	{
		using namespace monte_carlo;
		const auto f = [](const auto& x)
		{
			return x[0] + 2 * x[1];
		};
		const auto a = iid<2>({1, 3}, 64, f);
		const auto b = qmc<2>(16, f);
		const auto c = rqmc<2>({1, 3}, 4, 16, f);
		const auto d = correlated(std::array{1., 2., 3., 1., 3., 2.});
		if (!a || !b || !c || !d || a->units != 64 || !a->standard_error || b->units != 0 || b->standard_error ||
		    std::abs(b->value - 45. / 32) > 1e-12 || c->calls != 64 || c->units != 4 || !c->standard_error ||
		    d->value != 2 || d->standard_error || d->units != 0)
			return false;
		std::array<double, 4> estimates{};
		for (unsigned i = 0; i < 4; ++i)
		{
			auto part = rqmc<2>({1, 3 + i}, 1, 16, f);
			if (!part || part->standard_error || part->units != 1)
				return false;
			estimates[i] = part->value;
		}
		const auto mean = std::accumulate(estimates.begin(), estimates.end(), 0.) / 4;
		double sum = 0;
		for (auto x : estimates)
			sum += (x - mean) * (x - mean);
		return std::abs(c->value - mean) < 1e-13 && std::abs(*c->standard_error - std::sqrt(sum / 12)) < 1e-13 &&
		       !rqmc<2>({1, ~0u}, 2, 16, f) && !qmc<33>(16, f) && !iid<2>({}, 0, f);
	}
} // namespace almond::math::tests
