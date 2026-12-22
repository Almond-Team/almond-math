#pragma once

#include "almond/math/dynamics/orbit.hpp"
#include "almond/math/numbers/arithmetic.hpp"

namespace almond::math::fractals
{
	enum class PowerMap
	{
		mandelbrot,
		julia,
		multibrot,
		multijulia,
		tricorn,
		multicorn,
		burning_ship
	};
	enum class EscapeRule
	{
		parameter_plane,
		quadratic_radius,
		polynomial_bound,
		threshold,
		disabled
	};

	template <class T>
	struct Escape
	{
		EscapeRule rule;
		T radius;
		[[nodiscard]] auto operator()(numbers::Complex<T> z, dynamics::StepIndex) const -> dynamics::Criteria
		{
			if (!numbers::is_finite(z))
				return {false, false, false, dynamics::Fault::nonfinite};
			if (rule == EscapeRule::disabled)
				return {};
			return {false, std::hypot(z.real, z.imaginary) > radius};
		}
	};

	template <class T>
	struct Power
	{
		PowerMap family;
		numbers::Complex<T> c;
		int degree = 2;
		[[nodiscard]] constexpr auto exponent() const -> int
		{
			switch (family)
			{
				case PowerMap::multibrot:
				case PowerMap::multijulia:
				case PowerMap::multicorn:
					return degree;
				default:
					return 2;
			}
		}
		[[nodiscard]] auto escape() const -> Escape<T>
		{
			using enum PowerMap;
			if (family != julia && family != multijulia)
				return {EscapeRule::parameter_plane, T{2}};
			const auto magnitude = std::hypot(c.real, c.imaginary);
			if (exponent() == 2)
				return {EscapeRule::quadratic_radius, T{.5} + std::sqrt(T{.25} + magnitude)};
			return {EscapeRule::polynomial_bound, std::max(T{2}, magnitude)};
		}
	};

	struct PowerStep
	{
		template <class T>
		auto operator()(numbers::Complex<T> z, const Power<T>& p, dynamics::StepIndex) const
			-> dynamics::Checked<numbers::Complex<T>>
		{
			if (p.exponent() < 2)
				return std::unexpected(dynamics::Fault::invalid_parameters);
			if (p.family == PowerMap::burning_ship)
				z = {std::abs(z.real), std::abs(z.imaginary)};
			if (p.family == PowerMap::tricorn || p.family == PowerMap::multicorn)
				z = numbers::conjugate(z);
			if (p.exponent() == 2)
				return z * z + p.c;
			auto raised = numbers::try_powi(z, p.exponent());
			if (!raised)
				return std::unexpected(dynamics::Fault::nonfinite);
			return *raised + p.c;
		}
	};

	template <class T, class Observer>
	struct PowerResult
	{
		Power<T> map;
		Escape<T> escape;
		dynamics::Orbit<numbers::Complex<T>, Observer> orbit;
	};

	/// The sample is c in parameter families and z0 in dynamical families.
	template <class T, class Observer = dynamics::Unobserved>
	[[nodiscard]] auto power_orbit(PowerMap family, numbers::Complex<T> sample, dynamics::StepIndex limit,
	                               numbers::Complex<T> fixed = {}, int degree = 2, Observer observer = {})
		-> PowerResult<T, Observer>
	{
		using C = numbers::Complex<T>;
		const bool julia = family == PowerMap::julia || family == PowerMap::multijulia;
		Power<T> p{family, julia ? fixed : sample, degree};
		const dynamics::Recurrence map{[](C initial, const Power<T>& power, dynamics::StepIndex) -> dynamics::Checked<C>
		                               {
										   if (power.exponent() < 2 || !numbers::is_finite(power.c))
											   return std::unexpected(dynamics::Fault::invalid_parameters);
										   return initial;
									   },
		                               PowerStep{}};
		const auto escape = p.escape();
		return {p, escape, dynamics::trace(map, julia ? sample : C{}, p, limit, escape, std::move(observer))};
	}
} // namespace almond::math::fractals
