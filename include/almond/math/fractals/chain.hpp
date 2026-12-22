#pragma once

#include <stdexcept>

#include "almond/math/fractals/flame.hpp"
#include "almond/math/fractals/selection.hpp"

namespace almond::math::fractals::flame
{
	enum class FailurePolicy
	{
		stop,
		restart
	};
	template <class T, size_t N>
	struct Chain
	{
		Particle<T, N> point;
		std::uint32_t id{};
		std::uint64_t next{}, rejected{}, observer_failures{};
		std::optional<size_t> previous;
		bool stopped = false;
	};
	template <class T, size_t N>
	[[nodiscard]] auto evolve(Chain<T, N>& chain, const Map<T, N>& map, size_t index, const auto& draw,
	                          FailurePolicy policy = FailurePolicy::stop, Particle<T, N> restart = {})
		-> std::expected<void, NumericError>
	{
		if (chain.stopped || chain.next > UINT32_MAX)
			return std::unexpected(NumericError::out_of_range);
		if (policy == FailurePolicy::restart &&
		    (!detail::finite(restart.position.coordinates()) ||
		     !(restart.color >= 0 && restart.color <= 1 && restart.opacity >= 0 && restart.opacity <= 1)))
			return std::unexpected(NumericError::invalid_argument);
		auto p = map.apply(chain.point, draw);
		++chain.next;
		if (!p)
		{
			++chain.rejected;
			if (policy == FailurePolicy::stop || p.error() == NumericError::invalid_argument)
				chain.stopped = true;
			else
			{
				chain.point = restart;
				chain.previous.reset();
			}
			return std::unexpected(p.error());
		}
		chain.point = *p;
		chain.previous = index;
		return {};
	}
} // namespace almond::math::fractals::flame

namespace almond::math::fractals::flame
{
	constexpr auto valid_slots(size_t count) -> bool
	{
		return count < (size_t(1) << 28);
	}
	struct Source
	{
		sampling::Stream stream;
		std::uint32_t id, step, retry = 0;
		bool observation = false;
		[[nodiscard]] auto index() const -> std::uint32_t
		{
			return sampling::philox_word(stream, {id, step, 0, retry});
		}
		[[nodiscard]] auto operator()(size_t slot, unsigned count) const -> Draws
		{
			if (!valid_slots(slot + 1) || slot >= 0x0fffffffu || count > 5)
				throw std::out_of_range("flame draw");
			const auto first = (observation ? 0x80000000u : 0u) + 8 * (std::uint32_t(slot) + 1);
			Draws out{};
			for (unsigned k = 0; k < count; ++k)
				out[k] = sampling::philox_word(stream, {id, step, first + k, retry});
			return out;
		}
	};
	template <class T, size_t N>
	struct Series
	{
		const MapSelection& selection;
		std::span<const Map<T, N>> maps;
		sampling::Stream key;
		std::uint32_t warmup;
		const Map<T, N>* final = nullptr;
		FailurePolicy policy = FailurePolicy::stop;
		Particle<T, N> restart{};
		[[nodiscard]] auto advance(Chain<T, N>& chain, std::uint64_t count, auto&& observe) const
			-> std::expected<void, NumericError>
		{
			if (chain.next > UINT32_MAX || !sampling::contains_range(std::uint32_t(chain.next), count))
				return std::unexpected(NumericError::out_of_range);
			if (chain.stopped || maps.size() != selection.size() || (chain.previous && *chain.previous >= maps.size()))
				return std::unexpected(NumericError::invalid_argument);
			for (auto& m : maps)
				if (!valid_slots(m.variations.size()) || !m.valid())
					return std::unexpected(NumericError::invalid_argument);
			if (final && (!valid_slots(final->variations.size()) || !final->valid()))
				return std::unexpected(NumericError::invalid_argument);
			for (std::uint64_t k = 0; k < count; ++k)
			{
				const auto step = std::uint32_t(chain.next);
				Source draw{key, chain.id, step};
				auto index = selection.choose(chain.previous, draw.index());
				if (!index)
					return std::unexpected(index.error());
				const auto accepted = evolve(chain, maps[*index], *index, draw, policy, restart);
				if (!accepted)
				{
					if (chain.stopped || chain.next == step)
						return std::unexpected(accepted.error());
					continue;
				}
				if (step < warmup)
					continue;
				auto sample = chain.point;
				if (final)
				{
					draw.observation = true;
					auto output = final->apply(sample, draw);
					if (!output)
					{
						++chain.observer_failures;
						continue;
					}
					output->opacity *= sample.opacity;
					sample = *output;
				}
				observe(chain.id, step, *index, std::as_const(sample));
			}
			return {};
		}
	};
} // namespace almond::math::fractals::flame
