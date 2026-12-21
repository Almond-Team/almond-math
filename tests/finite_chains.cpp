#include "../examples/flame.hpp"
#include "almond/math/markov/step.hpp"
#include "fourier_cases.hpp"
namespace almond::math::tests
{
	auto finite_chains() -> bool
	{
		using namespace markov;
		Law eye{1, 0, 0, 1};
		if (Transition::make(2, eye, -.1) || Transition::make(2, eye, 1) ||
		    Transition::make(2, Law{.9, .1, .2, .3}).error().row != 1 ||
		    Transition::from_weights(2, Law{1, 0, 0, 0}).error().row != 1 ||
		    Transition::from_weights(2, Law{1, 1, -1, 2}))
			return false;
		auto identity = Transition::make(2, eye)->classes().value();
		if (identity.size() != 2 || !identity[1].absorbing() || identity[0].stationary != Law{1, 0})
			return false;
		auto flip = Transition::make(2, Law{0, 1, 1, 0})->classes().value();
		if (flip.size() != 1 || flip[0].period != 2 || flip[0].stationary != Law{.5, .5})
			return false;
		auto reducible = Transition::make(2, Law{0, 1, 0, 1})->classes().value();
		if (reducible[0].closed || !reducible[0].stationary.empty() || !reducible[1].absorbing())
			return false;
		auto p = Transition::from_weights(2, Law{9, 1, 2, 8}).value();
		auto v = p.classes().value();
		if (v.size() != 1 || v[0].period != 1 || std::abs(v[0].stationary[0] - 2. / 3) > 1e-14 ||
		    !p.detailed_balance(v[0].stationary).value() || p.detailed_balance(Law{.5, .5}).value() ||
		    p.step(0, .9) != 1 || p.step(1, 1))
			return false;
		Law x{0, 1};
		for (int i = 1; i <= 128; i++)
		{
			x = p.propagate(x).value();
			if (std::abs(x[0] + x[1] - 1) > 1e-13 || std::abs(x[1] - (1 + 2 * std::pow(.7, i)) / 3) > 1.e-13)
				return false;
		}
		auto flame = examples::Flame::make({1, 1}, {0, 1, 1, 0}).value();
		for (unsigned i = 0; i < 32; i++)
		{
			examples::Flame::Particle a;
			unsigned k = sampling::sample_word({17, i, 1, 2}) & 1;
			flame.advance(a, k ? .75 : .25).value();
			auto r = 1.25 * 1.25 + .625 * .625;
			if (a.last != k || a.x != (k ? 1.25 / r : std::sin(1.25)) || a.y != (k ? -.625 / r : std::sin(-.625)))
				return false;
			auto b = a;
			auto map = [](auto& copy)
			{
				copy.x += 1;
				copy.color = 0;
			};
			if (flame.observe(a, 1, map))
				return false;
			for (unsigned step = 0; step < 24; step++)
			{
				auto prev = a.last;
				flame.advance(a, .75).value();
				flame.advance(b, .75).value();
				auto observed = flame.observe(a, 1, map).value();
				if (observed.x != a.x + 1 || a.x != b.x || a.color != b.color || a.last != 1 - prev)
					return false;
			}
		}
		State<int> state{2, 0, {}};
		Proposal<int> q{7, 0, std::log(.8), std::log(.2)};
		auto result = metropolis(state, q, .5).value();
		if (result.decision != Decision::rejected || std::abs(std::exp(result.log_probability) - .25) > 1e-14 ||
		    state.value != 2)
			return false;
		if (metropolis(state, q, .1)->decision != Decision::accepted || state.value != 7 ||
		    state.statistics.rate() != .5)
			return false;
		q.log_reverse = -std::numeric_limits<double>::infinity();
		if (metropolis(state, q, .1)->decision != Decision::irreversible)
			return false;
		q.log_target = -std::numeric_limits<double>::infinity();
		if (metropolis(state, q, .1)->decision != Decision::outside)
			return false;
		q.log_target = NAN;
		return !metropolis(state, q, .1) && state.statistics.attempted == 4;
	}
} // namespace almond::math::tests
