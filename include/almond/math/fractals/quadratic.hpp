#pragma once
#include "almond/math/dynamics/step.hpp"
namespace almond::math::fractals
{
	struct Quadratic
	{
		template <class T>
		[[nodiscard]] constexpr auto operator()(const T& state, const T& parameter, dynamics::StepIndex) const
			-> decltype(state * state + parameter)
		{
			return state * state + parameter;
		}
	};
} // namespace almond::math::fractals
