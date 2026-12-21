#include "almond/math/monte_carlo/mis.hpp"
#include "almond/math/probability/mixed_law.hpp"
#include "sampling_cases.hpp"
namespace almond::math::tests
{
	auto mis() -> bool
	{
		using namespace monte_carlo;
		using namespace probability;
		using D = Density<Measure::solid_angle>;
		constexpr Support s{4, 5};
		constexpr auto f = D::make(s, .5);
		constexpr std::array p{f, f};
		constexpr FixedCounts<2> n{1, 3};
		constexpr ChoiceProbabilities<2> q{.25, .75};
		for (auto mode : {Heuristic::balance, Heuristic::power_two})
		{
			const auto expected = mode == Heuristic::balance ? .25 : .1;
			const auto fixed = mis_weights(p, n, mode), one = mis_weights(p, q, mode);
			if (!fixed || !one || std::abs((*fixed)[0] - expected) > 1e-14 || *fixed != *one)
				return false;
			double x = 0, y = 0;
			for (unsigned i = 0; i < 2; ++i)
			{
				x += n[i] * mis_contribution(1, i, p, n, mode).value();
				y += q[i] * mis_contribution(1, i, p, q, mode).value();
			}
			if (std::abs(x - 2) > 1e-12 || std::abs(y - 2) > 1e-12)
				return false;
			using Mixed = MixedLaw<int, Measure::solid_angle>;
			const auto emitter = Mixed::make(s, std::array{Mixed::Atom{7, Mass<>::make(s, .25)}}).value();
			const auto plain = Mixed::make(s, {}).value();
			const std::array atom{emitter.evaluate(7, f).atom, plain.evaluate(7, f).atom};
			if (mis_weights(atom, n, mode).value() != std::array{1., 0.} || mis_contribution(1, 1, atom, q, mode))
				return false;
			if (mis_weights(std::array{D::outside(s), D::make(s, 0)}, n, mode) ||
			    mis_weights(std::array{f, D::make({}, 1)}, n, mode) ||
			    mis_weights(p, ChoiceProbabilities<2>{1., 1.}, mode))
				return false;
			const auto big = D::make(s, std::numeric_limits<double>::max());
			const auto scaled = mis_weights(std::array{big, big}, n, mode);
			if (!scaled || !std::isfinite((*scaled)[0]) || !std::isfinite((*scaled)[1]) ||
			    std::abs((*scaled)[0] - expected) > 4 * std::numeric_limits<double>::epsilon() ||
			    std::abs((*scaled)[1] - (1 - expected)) > 4 * std::numeric_limits<double>::epsilon())
				return false;
		}
		return true;
	}
} // namespace almond::math::tests
