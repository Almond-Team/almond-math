#pragma once

#include <limits>
#include <optional>
#include <vector>

#include "almond/math/calculus/difference.hpp"
#include "almond/math/numbers/functions.hpp"

namespace almond::math::calculus
{
	enum class Stop
	{
		converged,
		budget,
		roundoff,
		rejected
	};
	template <std::floating_point T>
	struct Refinement
	{
		std::optional<T> estimate, error;
		std::vector<T> steps;
		std::size_t evaluations{};
		Stop stop = Stop::budget;
		std::optional<ProbeError> failure;
	};

	template <std::floating_point T>
	[[nodiscard]] auto step_size(T x, Stencil mode = Stencil::central, T scale = T{1}) -> T
	{
		int power = 2;
		if (mode == Stencil::central)
			power = 3;
		if (mode == Stencil::second)
			power = 4;
		if (mode == Stencil::five_point)
			power = 5;
		if (!(scale > 0) || !std::isfinite(scale) || !std::isfinite(x))
			return std::numeric_limits<T>::quiet_NaN();
		return std::max(std::abs(x), scale) * std::pow(std::numeric_limits<T>::epsilon(), T{1} / static_cast<T>(power));
	}

	/// Halve the step on each row. Central formulas have only even error powers.
	template <typename F, std::floating_point T, typename Domain = Unrestricted>
	[[nodiscard]] auto refine(F&& f, T x, T h, std::size_t budget, Stencil mode = Stencil::central,
	                          T tolerance = std::sqrt(std::numeric_limits<T>::epsilon()), Domain domain = {})
		-> Refinement<T>
	{
		Refinement<T> report;
		const auto cost = fd::formula(mode).count;
		if (!cost || !std::isfinite(tolerance) || tolerance < 0)
		{
			report.stop = Stop::rejected;
			report.failure = ProbeError{DifferenceError::invalid_step};
			return report;
		}
		std::vector<T> previous;
		auto call = [&](T v) -> T
		{
			++report.evaluations;
			return std::invoke(f, v);
		};
		while (budget - report.evaluations >= cost)
		{
			report.steps.push_back(h);
			auto raw = difference(call, x, h, mode, domain);
			if (!raw)
			{
				report.stop = Stop::rejected;
				report.failure = raw.error();
				return report;
			}
			if (!report.estimate)
				report.estimate = *raw;
			std::vector<T> row{*raw};
			const auto one_sided = mode == Stencil::forward || mode == Stencil::backward;
			T divisor = one_sided ? T{2} : mode == Stencil::five_point ? T{16} : T{4};
			for (T prior : previous)
			{
				const auto current = row.back();
				if (!std::isfinite(divisor))
				{
					report.stop = Stop::roundoff;
					return report;
				}
				const auto corrected = current + (current - prior) / (divisor - 1);
				if (!std::isfinite(corrected))
				{
					report.stop = Stop::roundoff;
					return report;
				}
				row.push_back(corrected);
				const auto error = std::max(std::abs(corrected - current), std::abs(corrected - prior));
				if (!report.error || error < *report.error)
				{
					report.error = error;
					report.estimate = corrected;
				}
				if (error <= tolerance * std::max(T{1}, std::abs(corrected)))
				{
					report.stop = Stop::converged;
					return report;
				}
				divisor *= one_sided ? T{2} : T{4};
			}
			if (previous.size() >= 2 && std::abs(row.back() - previous.back()) > T{2} * *report.error)
			{
				report.stop = Stop::roundoff;
				return report;
			}
			previous = std::move(row);
			h /= T{2};
		}
		return report;
	}

	/// Opt in only for a real function admitting analytic continuation at the sample.
	template <typename F, std::floating_point T>
	[[nodiscard]] auto complex_step(F&& f, T x, T h) -> std::expected<T, ProbeError>
	{
		if (!(h > 0) || !std::isfinite(h))
			return std::unexpected(ProbeError{DifferenceError::invalid_step});
		if (!std::isfinite(x))
			return std::unexpected(ProbeError{DifferenceError::non_finite});
		auto value = std::invoke(f, numbers::Complex<T>{x, h});
		if constexpr (std::same_as<decltype(value), std::expected<numbers::Complex<T>, NumericError>>)
		{
			if (!value)
				return std::unexpected(ProbeError{DifferenceError::domain, 1});
			return fd::checked(value->imaginary / h);
		}
		else
		{
			static_assert(std::same_as<decltype(value), numbers::Complex<T>>);
			if (!numbers::is_finite(value))
				return std::unexpected(ProbeError{DifferenceError::non_finite, 1});
			return fd::checked(value.imaginary / h);
		}
	}
} // namespace almond::math::calculus
