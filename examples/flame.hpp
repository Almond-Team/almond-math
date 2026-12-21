#pragma once
#include <array>
#include <optional>

#include "almond/math/markov/transition.hpp"
namespace almond::math::examples
{
	struct Flame
	{
		struct Particle
		{
			double x = .5, y = -.25, color{};
			std::size_t last = 2, steps{};
		};
		markov::Transition first, conditional;
		static auto make(std::array<double, 2> density, std::array<double, 4> chaos)
			-> std::expected<Flame, NumericError>
		{
			for (auto c : chaos)
				if (c < 0 || !std::isfinite(c))
					return std::unexpected(NumericError::invalid_argument);
			auto f = markov::Transition::from_weights(2, std::array{density[0], density[1], density[0], density[1]});
			for (unsigned j = 0; j < 4; j++)
				chaos[j] *= density[j % 2];
			auto t = markov::Transition::from_weights(2, chaos);
			if (!f || !t)
				return std::unexpected(NumericError::invalid_argument);
			return Flame{*f, *t};
		}
		auto advance(Particle& p, double u) const -> std::expected<void, NumericError>
		{
			auto choice = p.steps ? conditional.step(p.last, u) : first.step(0, u);
			if (!choice)
				return std::unexpected(choice.error());
			auto x = p.x * 2 + .25, y = p.y * 3 + .125, r = x * x + y * y;
			if (*choice && r == 0)
				return std::unexpected(NumericError::zero_divisor);
			p.x = *choice ? x / r : std::sin(x);
			p.y = *choice ? y / r : std::sin(y);
			p.color = .5 * (p.color + double(*choice));
			p.last = *choice;
			++p.steps;
			return {};
		}
		template <class Map>
		auto observe(Particle p, std::size_t burn, Map map) const -> std::optional<Particle>
		{
			if (p.steps <= burn)
				return std::nullopt;
			map(p);
			return p;
		}
	};
} // namespace almond::math::examples
