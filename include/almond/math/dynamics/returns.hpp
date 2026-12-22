#pragma once

#include "almond/math/calculus/ode/events.hpp"
#include "almond/math/dynamics/maps.hpp"

namespace almond::math::dynamics
{
	template <class T>
	struct ReturnPeriod
	{
		StepIndex steps;
		T residual;
	};
	template <class X, class P>
	[[nodiscard]] auto bifurcation(std::span<const P> params, X initial, StepIndex burn, StepIndex kept,
	                               const auto& map, auto&& output) -> std::expected<void, NumericError>
	{
		if (kept > UINT64_MAX - burn)
			return std::unexpected(NumericError::out_of_range);
		for (size_t row = 0; row < params.size(); ++row)
		{
			auto x = initial;
			for (StepIndex i = 0; i < burn + kept; ++i)
			{
				x = map(x, params[row], i);
				if (!std::isfinite(calculus::ode::Linear::norm(x)))
					return std::unexpected(NumericError::non_finite);
				if (i >= burn)
					output(row, params[row], i + 1, std::as_const(x));
			}
		}
		return {};
	}
	template <class X, class T>
	[[nodiscard]] auto return_period(std::span<const X> x, size_t maximum, T tolerance)
		-> std::expected<ReturnPeriod<T>, NumericError>
	{
		if (!(tolerance >= 0) || !std::isfinite(tolerance) || !maximum)
			return std::unexpected(NumericError::invalid_argument);
		for (size_t p = 1; p <= std::min(maximum, x.size() / 2); ++p)
		{
			T worst{};
			for (size_t i = p; i < x.size(); ++i)
			{
				T d = calculus::ode::Linear::norm(x[i] - x[i - p]);
				if (!std::isfinite(d))
					return std::unexpected(NumericError::non_finite);
				worst = std::max(worst, d);
			}
			if (worst <= tolerance)
				return ReturnPeriod<T>{p, worst};
		}
		return std::unexpected(NumericError::no_convergence);
	}
	template <class T, class X>
	[[nodiscard]] auto poincare(T start, T end, X x, const auto& field, calculus::ode::Options<T> options, auto section,
	                            calculus::ode::Direction direction, auto&& output)
	{
		return calculus::ode::events(
			start, end, x, field, options, section, direction, false,
			[&](T t, const X& point)
			{
				output(t, point, std::abs(section(t, point)));
			},
			[](auto&&, auto) {});
	}
} // namespace almond::math::dynamics
