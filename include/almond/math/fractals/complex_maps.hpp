#pragma once

#include <span>
#include <variant>

#include "almond/math/fractals/power_maps.hpp"
#include "almond/math/numbers/functions.hpp"

namespace almond::math::fractals
{
	enum class ComplexMap
	{
		phoenix,
		rational_julia,
		magnet,
		sine,
		cosine,
		exponential
	};

	template <class T>
	struct Memory
	{
		numbers::Complex<T> z, previous{};
		friend bool operator==(const Memory&, const Memory&) = default;
	};

	template <class T>
	struct Formula
	{
		ComplexMap family;
		numbers::Complex<T> c, weight{1}, pole{};
	};

	template <class T>
	using Operation = std::variant<Power<T>, Formula<T>>;

	template <class T>
	[[nodiscard]] auto complex_step(Memory<T> state, const Formula<T>& formula) -> dynamics::Checked<Memory<T>>
	{
		using C = numbers::Complex<T>;
		using dynamics::Fault;
		using enum ComplexMap;
		const auto [z, previous] = state;
		const auto [family, c, weight, pole] = formula;
		if (!numbers::is_finite(z) || !numbers::is_finite(previous))
			return std::unexpected(Fault::nonfinite);
		if (!numbers::is_finite(c) || !numbers::is_finite(weight) || !numbers::is_finite(pole))
			return std::unexpected(Fault::invalid_parameters);
		C value{};
		switch (family)
		{
			case phoenix:
				value = z * z + c + weight * previous;
				break;
			case rational_julia:
			case magnet:
				{
					const auto a = family == magnet ? z * z + c - C{1} : weight;
					const auto b = family == magnet ? z + z + c - C{2} : z - pole;
					if (b == C{})
						return std::unexpected(Fault::singular);
					// try_solve_right solves value * denominator = numerator.
					const auto ratio = numbers::try_solve_right(b, a);
					if (!ratio)
						return std::unexpected(Fault::nonfinite);
					value = family == magnet ? *ratio * *ratio : z * z + c + *ratio;
					break;
				}
			case sine:
			case cosine:
			case exponential:
				{
					const auto result = family == sine   ? numbers::try_sin(z) :
					                    family == cosine ? numbers::try_cos(z) :
					                                       numbers::try_exp(z);
					if (!result)
						return std::unexpected(Fault::nonfinite);
					value = *result + c;
					break;
				}
			default:
				return std::unexpected(Fault::invalid_parameters);
		}
		if (!numbers::is_finite(value))
			return std::unexpected(Fault::nonfinite);
		return Memory<T>{value, z};
	}

	template <class T>
	struct Sequence
	{
		std::span<const Operation<T>> maps;
		auto initialize(Memory<T> state, int, dynamics::StepIndex) const -> dynamics::Checked<Memory<T>>
		{
			if (maps.empty())
				return std::unexpected(dynamics::Fault::invalid_parameters);
			for (const auto& item : maps)
			{
				if (const auto* p = std::get_if<Power<T>>(&item))
				{
					if (!numbers::is_finite(p->c) || p->exponent() < 2)
						return std::unexpected(dynamics::Fault::invalid_parameters);
				}
				else
				{
					const auto& f = std::get<Formula<T>>(item);
					if (!numbers::is_finite(f.c) || !numbers::is_finite(f.weight) || !numbers::is_finite(f.pole))
						return std::unexpected(dynamics::Fault::invalid_parameters);
				}
			}
			if (!numbers::is_finite(state.previous))
				return std::unexpected(dynamics::Fault::nonfinite);
			return state;
		}
		auto step(Memory<T> state, int, dynamics::StepIndex i) const -> dynamics::Checked<Memory<T>>
		{
			if (maps.empty())
				return std::unexpected(dynamics::Fault::invalid_parameters);
			const auto& item = maps[i % maps.size()];
			if (const auto* p = std::get_if<Power<T>>(&item))
			{
				auto value = PowerStep{}(state.z, *p, i);
				if (!value)
					return std::unexpected(value.error());
				return Memory<T>{*value, state.z};
			}
			return complex_step(state, std::get<Formula<T>>(item));
		}
	};

	template <class T, class Observer = dynamics::Unobserved>
	[[nodiscard]] auto complex_orbit(Memory<T> start, Sequence<T> sequence, dynamics::StepIndex limit,
	                                 Escape<T> escape = {EscapeRule::disabled, 0}, Observer observer = {})
	{
		using namespace dynamics;
		const Recurrence map{[sequence, escape](Memory<T> state, int p, StepIndex i) -> Checked<Memory<T>>
		                     {
								 if (escape.rule != EscapeRule::disabled &&
								     (!(escape.radius > 0) || !std::isfinite(escape.radius)))
									 return std::unexpected(Fault::invalid_parameters);
								 return sequence.initialize(state, p, i);
							 },
		                     [sequence](Memory<T> state, int p, StepIndex i)
		                     {
								 return sequence.step(state, p, i);
							 }};
		return trace(
			map, start, 0, limit,
			[escape](const Memory<T>& state, StepIndex i)
			{
				return escape(state.z, i);
			},
			std::move(observer));
	}
} // namespace almond::math::fractals
