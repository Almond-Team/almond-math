#include "almond/math/fractals/selection.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_choices() -> bool
	{
		using namespace fractals;
		const auto d = std::array{1., 3.};
		if (MapWeights::make(d, std::array{1., 1., 0., 0.}).error().row != 1 ||
		    MapWeights::make(d, std::array{-1., 1., 1., 0.}) || MapWeights::make(std::array{INFINITY * 1., 1.}) ||
		    MapSelection::make(MapWeights::make(std::array{1., 0x1p-40}).value()))
			return false;
		auto weights = MapWeights::make(d, std::array{0., 1., 1., 0.}).value();
		auto table = MapSelection::make(weights).value();
		if (table.choose({}, 0x3fffffff) != 0u || table.choose({}, 0x40000000) != 1u || table.choose(0, 0) != 1u ||
		    table.choose(1, UINT32_MAX) != 0u || table.choose(2, 0))
			return false;
		using A = AffineMap<double, 2>;
		std::array<A, 2> maps{};
		maps[1].translation = geometry::Displacement<double, void, 2>{linalg::make_vec(1., 0.)};
		auto view = std::span<const A>{maps};
		const auto layer = branch(view, weights, {}, 3, 2).value();
		if (layer.size() != 2 || layer[0].mass != .25 || layer[1].mass != .75 || layer[1].previous != 1)
			return false;
		unsigned right = 0;
		for (unsigned i = 0; i < 32768; ++i)
		{
			Branch<double, 2> x{};
			for (unsigned step = 0; step < 3; ++step)
				x = choose_affine(view, table, x, sampling::philox_word({41, 8}, {i, step, 0, 0})).value();
			if (x.point.coordinates()[0] != double(*x.previous))
				return false;
			right += *x.previous == 1;
		}
		const auto ptr = table.rows()[0].bins().data();
		maps[1].translation = geometry::Displacement<double, void, 2>{linalg::make_vec(0., 2.)};
		if (choose_affine(view, table, {}, UINT32_MAX)->point.coordinates()[1] != 2 ||
		    table.rows()[0].bins().data() != ptr)
			return false;
		const auto three =
			MapWeights::make(std::array{1., 3., 5.}, std::array{1., 2., 1., 1., 1., 1., 0., 1., 2.}).value();
		const auto quantized = MapSelection::make(three).value();
		for (unsigned i = 0; i < 3; ++i)
			for (unsigned j = 0; j < 3; ++j)
				if (std::abs(quantized.rows()[1 + i].pmf(j).value() - three.row(i)[j]) > 0x1p-32)
					return false;
		if (std::abs(right / 32768. - layer[1].mass) >= .012)
			return false;
		const double bound = std::sqrt(std::log(2 * 8 / .001) / (2 * 4096));
		for (unsigned replicate = 0; replicate < 8; ++replicate)
		{
			unsigned last = 0;
			for (unsigned i = 0; i < 4096; ++i)
			{
				std::optional<size_t> previous;
				for (unsigned k = 0; k < 129; ++k)
					previous = table.choose(previous, sampling::philox_word({41, replicate}, {i, k, 0, 0})).value();
				last += *previous == 1;
			}
			if (std::abs(last / 4096. - .75) > bound)
				return false;
		}
		return true;
	}
} // namespace almond::math::tests
