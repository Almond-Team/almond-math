#pragma once
#include <functional>
#include <numbers>

#include "almond/math/polynomial/chebyshev.hpp"

namespace almond::math::polynomial
{
	enum class Nodes
	{
		roots,
		lobatto
	};
	enum class FitStop
	{
		fixed_degree,
		tolerance,
		degree_limit,
		budget
	};
	struct FitOptions
	{
		Nodes nodes{Nodes::roots};
		std::size_t degree{8};
		std::size_t budget{256};
		std::optional<double> tolerance{};
	};
	template <typename T>
	struct Fit
	{
		std::optional<ChebyshevSeries<T>> series;
		std::size_t evaluations{}, controls{};
		std::optional<T> estimated_error;
		FitStop stop{FitStop::budget};
	};

	struct DirectCoefficients
	{
		template <class T>
		auto operator()(Nodes nodes, std::span<const T> y, std::span<const T> theta, std::span<T> coefficients) const
			-> std::expected<void, NumericError>
		{
			const auto n = y.size();
			if (!n || theta.size() != n || coefficients.size() != n)
				return std::unexpected(NumericError::invalid_argument);
			const auto degree = n - 1;
			const bool endpoints = nodes == Nodes::lobatto && degree != 0;
			for (std::size_t k = 0; k < n; ++k)
			{
				T sum{};
				for (std::size_t i = 0; i < n; ++i)
				{
					T value = y[i] * std::cos(T(k) * theta[i]);
					if (endpoints && (i == 0 || i == degree))
						value /= 2;
					sum += value;
				}
				if (k == 0 || (endpoints && k == degree))
					sum /= 2;
				coefficients[k] = sum * (T{2} / T(endpoints ? degree : n));
				if (!std::isfinite(coefficients[k]))
					return std::unexpected(NumericError::out_of_range);
			}
			return {};
		}
	};

	/// Sample once per node. The midpoint of every adjacent pair is reserved for validation.
	template <detail::SupportedCoefficient T = double, class F, class Transform = DirectCoefficients>
	[[nodiscard]] auto fit_chebyshev(F&& f, Domain d, FitOptions options = {}, Transform transform = {})
		-> std::expected<Fit<T>, NumericError>
	{
		const auto axis = conversion::parameter<Basis::chebyshev, T>(d);
		if (!axis)
			return std::unexpected(axis.error());
		if (options.tolerance && (!std::isfinite(*options.tolerance) || *options.tolerance < 0))
			return std::unexpected(NumericError::invalid_argument);
		if (options.degree >= std::vector<T>{}.max_size())
			return std::unexpected(NumericError::out_of_range);
		Fit<T> report;
		auto degree = options.tolerance ? std::min(options.degree, std::size_t{1}) : options.degree;
		for (;;)
		{
			const auto n = degree + 1;
			if (n > options.budget - report.evaluations)
				return report;
			const bool endpoints = options.nodes == Nodes::lobatto && degree != 0;
			std::vector<T> x(n), y(n), theta(n);
			for (std::size_t i = 0; i < n; ++i)
			{
				theta[i] = std::numbers::pi_v<T> * (T(i) + (endpoints ? T{} : T{.5})) / T(endpoints ? degree : n);
				x[i] = axis->origin + axis->scale * std::cos(theta[i]);
				if (endpoints && i == 0)
					x[i] = T(d.upper);
				if (endpoints && i == degree)
					x[i] = T(d.lower);
				if (!std::isfinite(x[i]) || (i && x[i] >= x[i - 1]))
					return std::unexpected(NumericError::out_of_range);
				y[i] = std::invoke(f, x[i]);
				++report.evaluations;
				if (!std::isfinite(y[i]))
					return std::unexpected(NumericError::non_finite);
			}
			report.series = ChebyshevSeries<T>{std::vector<T>(n), d};
			report.controls = 0;
			report.estimated_error.reset();
			auto computed = transform(options.nodes, std::span<const T>{y}, std::span<const T>{theta},
			                          std::span<T>{report.series->coefficients});
			if (!computed)
				return std::unexpected(computed.error());
			T maximum{};
			// A constant has only one node. Use both endpoints to check it.
			const auto checks = degree ? degree : 2;
			for (std::size_t i = 0; i < checks; ++i)
			{
				if (report.evaluations == options.budget)
					return report;
				const T control = degree ? std::midpoint(x[i], x[i + 1]) : T(i ? d.upper : d.lower);
				if (degree ? (control == x[i] || control == x[i + 1]) : control == x[0])
					return std::unexpected(NumericError::out_of_range);
				const T reference = std::invoke(f, control);
				++report.evaluations;
				++report.controls;
				if (!std::isfinite(reference))
					return std::unexpected(NumericError::non_finite);
				auto fit = clenshaw(*report.series, control);
				if (!fit || !std::isfinite(*fit - reference))
					return std::unexpected(NumericError::out_of_range);
				maximum = std::max(maximum, std::abs(*fit - reference));
			}
			report.estimated_error = maximum;
			if (!options.tolerance)
			{
				report.stop = FitStop::fixed_degree;
				return report;
			}
			if (maximum <= *options.tolerance)
			{
				report.stop = FitStop::tolerance;
				return report;
			}
			if (degree == options.degree)
			{
				report.stop = FitStop::degree_limit;
				return report;
			}
			degree = std::min(options.degree, degree * 2);
		}
	}
} // namespace almond::math::polynomial
