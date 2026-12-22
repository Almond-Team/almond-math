#pragma once

#include <span>
#include <vector>

#include "almond/math/dynamics/observations.hpp"
#include "almond/math/fractals/power_maps.hpp"
#include "almond/math/polynomial/evaluate.hpp"

namespace almond::math::fractals
{
	enum class Combine
	{
		any,
		all
	};

	/// Keep the indexed orbits. A failed lane makes a combined answer unavailable.
	template <class Results>
	[[nodiscard]] auto escaped(const Results& orbits, Combine rule) -> std::optional<bool>
	{
		if (orbits.empty())
			return {};
		bool result = rule == Combine::all;
		for (const auto& orbit : orbits)
		{
			using enum dynamics::Stop;
			switch (orbit.stop)
			{
				case escaped:
					if (rule == Combine::any)
						result = true;
					break;
				case converged:
				case budget:
				case periodic:
					if (rule == Combine::all)
						result = false;
					break;
				default:
					return {};
			}
		}
		return result;
	}

	template <class T, polynomial::Power P, class Observer = dynamics::Unobserved>
	[[nodiscard]] auto critical_orbits(const P& polynomial, std::span<const numbers::Complex<T>> critical,
	                                   dynamics::StepIndex limit, Escape<T> escape, const Observer& observer = {})
	{
		using C = numbers::Complex<T>;
		std::vector<dynamics::Orbit<C, Observer>> results;
		results.reserve(critical.size());
		const dynamics::Recurrence map{[escape](C point, const P& p, dynamics::StepIndex) -> dynamics::Checked<C>
		                               {
										   if (!p.size() || (escape.rule != EscapeRule::disabled &&
										                     (!(escape.radius > 0) || !std::isfinite(escape.radius))))
											   return std::unexpected(dynamics::Fault::invalid_parameters);
										   return point;
									   },
		                               [](C state, const P& p, dynamics::StepIndex)
		                               {
										   return polynomial::horner(p, state);
									   }};
		for (const auto& point : critical)
			results.push_back(dynamics::trace(map, point, polynomial, limit, escape, observer));
		return results;
	}
} // namespace almond::math::fractals
