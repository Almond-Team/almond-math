#include "almond/math/statistics/density_grid.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_grid() -> bool
	{
		using namespace statistics;
		using enum Observation;
		constexpr auto edge = RightEdge::include;
		constexpr auto norm = Normalization::accepted;
		using Grid = DensityGrid<3, 2>;
		const AxisBins x{{0, 1, 5}, edge}, y{{0, 1}, edge};
		auto a = Grid::make({x, y, y}).value();
		if (a.add({0, 0, 0}, 1, {1, 2}) != accepted || a.add({5, 1, 1}, 3, {2, 0}) != accepted ||
		    a.add({10, -1, 0}) != outside || a.add({}, NAN) != invalid || a.add({}, 1, {}, 1, true) != discarded ||
		    a.totals().count != std::array<std::uint64_t, 4>{2, 1, 1, 1} || a.mass(0, norm) != .25 ||
		    a.mass(1, norm) != .75 || a.density(0, norm) != .25 || a.density(1, norm) != .1875 ||
		    a.mass(1, Normalization::submitted) != .5)
			return false;
		using Plane = DensityGrid<2, 1>;
		auto empty = Plane::make({x, AxisBins{{0, 2}}}).value();
		auto b = empty, c = empty;
		if (b.add({0, 2}) != outside || !b.add({}, 1, {2}) || !c.add({}, 3, {6}) || !b.merge(c) || !b.merge(empty) ||
		    b.cells()[0].mean(0) != 5 || b.cells()[0].sums[0] != 20 || b.density(0, norm) != .5)
			return false;
		auto d = empty;
		if (!d.add({4, 0}, 0, {}, UINT64_MAX) || !c.add({4, 0}, 1))
			return false;
		const auto copy = d;
		if (d.merge(c) || copy.totals() != d.totals() || !std::ranges::equal(copy.cells(), d.cells()))
			return false;
		auto huge = empty;
		if (!huge.add({4, 0}, 1, {std::numeric_limits<double>::max()}) || huge.merge(huge) ||
		    huge.cells()[1].count != 1 || huge.merge(Plane::make({x, y}).value()))
			return false;
		return !Plane::make({x, AxisBins{{0, 0}}});
	}
} // namespace almond::math::tests
