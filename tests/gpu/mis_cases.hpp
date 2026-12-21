#pragma once
#include "almond/math/monte_carlo/mis.hpp"
#include "suite.hpp"

namespace gpu_tests
{
	inline void mis_cases(Suite& s, const Path& dir)
	{
		using namespace almond::math::monte_carlo;
		using namespace almond::math::probability;
		struct Trial
		{
			float a, b, x, y;
			bool one;
			unsigned status;
			double balance, power;
		};
		constexpr std::array trials{Trial{.5f, .5f, 1, 3, false, 0, .25, .1},
		                            Trial{.5f, .5f, .25f, .75f, true, 0, .25, .1},
		                            Trial{.25f, 0, 1, 3, false, 0, 1, 1},
		                            Trial{0, 0, 1, 3, false, 9, 0, 0},
		                            Trial{.25f, .125f, .5f, .5f, true, 0, 2. / 3, .8},
		                            Trial{.25f, .125f, .25f, .25f, true, 2, 0, 0},
		                            Trial{-1, .25f, 1, 1, false, 2, 0, 0},
		                            Trial{1, 1, 0, 1, false, 0, 0, 0}};
		Words in;
		for (auto t : trials)
		{
			for (float f : {t.a, t.b, t.x, t.y})
				in.push_back(std::bit_cast<unsigned>(f));
			in.push_back(t.one);
		}
		const auto out = s.run({dir / "mis_weights.spv"}, in, 8 * trials.size(), static_cast<unsigned>(trials.size()));
		for (std::size_t i = 0; i < trials.size(); ++i)
		{
			const auto t = trials[i];
			const auto p = std::array{Mass<>::make({}, t.a), Mass<>::make({}, t.b)};
			for (unsigned j = 0; j < 4; ++j)
			{
				const auto mode = j < 2 ? Heuristic::balance : Heuristic::power_two;
				const auto weights =
					t.one ?
						mis_weights(p, ChoiceProbabilities<2>{t.x, t.y}, mode) :
						mis_weights(p, FixedCounts<2>{static_cast<unsigned>(t.x), static_cast<unsigned>(t.y)}, mode);
				const unsigned code = weights ? 0u : weights.error() == Error::missing_support ? 9u : 2u;
				const auto offset = i * 8 + j * 2;
				s.check({"mis-status", "event", Rule::category}, offset, code, out[offset + 1], t.status);
				if (weights)
				{
					const double first = j < 2 ? t.balance : t.power;
					s.check({"mis-weight", "event"}, offset, (*weights)[j % 2], std::bit_cast<float>(out[offset]),
					        j % 2 ? 1 - first : first);
				}
			}
		}
	}
} // namespace gpu_tests
