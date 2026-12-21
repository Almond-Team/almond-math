#include <array>
#include <limits>

#include "almond/math/statistics/histogram.hpp"

namespace almond::math::tests
{
	auto histogram_cases() -> bool
	{
		using namespace statistics;
		constexpr std::array edges{0., 1., 3.};
		auto a = *Histogram::make(edges, RightEdge::exclude);
		auto b = *Histogram::make(edges, RightEdge::exclude);
		auto mismatch = *Histogram::make(edges, RightEdge::include);
		auto wrong = *Histogram::make(std::array{0., 1., 4.}, RightEdge::exclude);
		if (a.mass(0) || a.add(std::numeric_limits<double>::quiet_NaN()) || !a.add(-1) || !a.add(0) || !b.add(1) ||
		    !b.add(3) || !a.merge(b) || a.merge(mismatch) || !wrong.add(1) || a.merge(wrong))
			return false;
		if (a.in_range() != 2 || a.below() != 1 || a.above() != 1 || a.mass(0) != .5 || a.mass(1) != .5 ||
		    a.density(0) != .5 || a.density(1) != .25 || *a.density(0) + 2 * *a.density(1) != 1 || a.density(2))
			return false;
		if (!mismatch.add(3) || mismatch.above() != 0 || mismatch.bins()[1] != 1)
			return false;
		constexpr auto max = std::numeric_limits<std::uint64_t>::max();
		if (!b.add(3, max - 1) || a.merge(b) || a.in_range() != 2 || a.above() != 1 || b.add(3))
			return false;
		return a.add(.25, max - 2) && !a.add(1) && a.in_range() == max &&
		       !Histogram::make(std::array{1., 1.}, RightEdge::include);
	}
} // namespace almond::math::tests
