#pragma once
#include <numeric>
#include <span>

#include "almond/math/monte_carlo/importance.hpp"
#include "almond/math/sampling/philox.hpp"

namespace almond::math::monte_carlo
{
	enum class ErrorModel
	{
		independent,
		antithetic,
		stratified,
		control,
		qmc,
		rqmc,
		correlated
	};
	struct Estimate
	{
		double value;
		std::optional<double> standard_error;
		ErrorModel model;
		std::uint64_t units, calls, pilot_calls;
	};
	using Result = std::expected<Estimate, Error>;

	namespace internal
	{
		inline auto report(const statistics::Moments<>& moments, ErrorModel model, std::uint64_t calls,
		                   std::uint64_t pilot = 0) -> Result
		{
			if (!moments.count())
				return std::unexpected(Error::empty);
			const bool independent = model != ErrorModel::qmc && model != ErrorModel::correlated;
			Estimate e{moments.mean().value()[0], {}, model, independent ? moments.count() : 0, calls, pilot};
			if (independent && e.units > 1)
			{
				const auto se = moments.independent_standard_error(0, statistics::Normalization::frequency);
				if (!se || !std::isfinite(*se))
					return std::unexpected(Error::non_finite);
				e.standard_error = *se;
			}
			return e;
		}
		inline auto unit(sampling::Stream stream, sampling::Word index, sampling::Word stratum = 0) noexcept -> double
		{
			return (double(sampling::philox_word(stream, {index, stratum})) + .5) * 0x1p-32;
		}
	} // namespace internal

	/// The mean of a pair is one independent observation.
	template <class Function>
	[[nodiscard]] auto antithetic(sampling::Stream stream, sampling::Word pairs, Function&& f) -> Result
	{
		statistics::Moments<> means;
		for (sampling::Word i = 0; i < pairs; ++i)
		{
			const double u = internal::unit(stream, i);
			const double a = f(u), b = f(1 - u);
			if (!means.add(std::midpoint(a, b)))
				return std::unexpected(Error::non_finite);
		}
		return internal::report(means, ErrorModel::antithetic, 2ull * pairs);
	}

	struct Stratum
	{
		double mass;
		sampling::Word count;
	};
	/// f receives the stratum index and a conditional unit parameter.
	template <class Function>
	[[nodiscard]] auto stratified(sampling::Stream stream, std::span<const Stratum> strata, Function&& f) -> Result
	{
		if (strata.empty() || !sampling::contains_range(0, strata.size()))
			return std::unexpected(Error::invalid_design);
		double mass = 0;
		for (auto s : strata)
		{
			if (!std::isfinite(s.mass) || s.mass <= 0 || s.count == 0)
				return std::unexpected(Error::invalid_design);
			mass += s.mass;
		}
		if (std::abs(mass - 1) > 4 * double(strata.size()) * std::numeric_limits<double>::epsilon())
			return std::unexpected(Error::invalid_design);
		Estimate result{0, 0., ErrorModel::stratified, 0, 0, 0};
		for (std::size_t k = 0; k < strata.size(); ++k)
		{
			const auto [w, n] = strata[k];
			statistics::Moments<> values;
			for (sampling::Word i = 0; i < n; ++i)
				if (!values.add(f(k, internal::unit(stream, i, static_cast<sampling::Word>(k)))))
					return std::unexpected(Error::non_finite);
			result.value += w * values.mean().value()[0];
			result.calls += n;
			result.units += n;
			if (n < 2)
				result.standard_error.reset();
			if (result.standard_error)
			{
				const auto se = values.independent_standard_error(0, statistics::Normalization::frequency);
				if (!se)
					return std::unexpected(Error::non_finite);
				result.standard_error = std::hypot(*result.standard_error, w * (*se));
			}
		}
		if (!std::isfinite(result.value))
			return std::unexpected(Error::non_finite);
		return result;
	}
	struct Control
	{
		double integral;
		double coefficient;
	};
	struct Pilot
	{
		sampling::Stream stream;
		sampling::Word count;
	};

	/// The callback returns (integrand, control) on one and the same draw.
	template <class Function>
	[[nodiscard]] auto controlled(sampling::Stream stream, sampling::Word n, Control control, Function&& f) -> Result
	{
		if (!std::isfinite(control.integral) || !std::isfinite(control.coefficient))
			return std::unexpected(Error::invalid_design);
		statistics::Moments<> values;
		for (sampling::Word i = 0; i < n; ++i)
		{
			const auto [x, y] = f(internal::unit(stream, i));
			if (!values.add(x - control.coefficient * (y - control.integral)))
				return std::unexpected(Error::non_finite);
		}
		return internal::report(values, ErrorModel::control, n);
	}
	template <class Function>
	[[nodiscard]] auto controlled(sampling::Stream stream, sampling::Word n, double integral, Pilot pilot, Function&& f)
		-> Result
	{
		if (pilot.count < 2 || n == 0 || !std::isfinite(integral) ||
		    (pilot.stream.seed == stream.seed && pilot.stream.replicate == stream.replicate))
			return std::unexpected(Error::invalid_design);
		statistics::Moments<2> values;
		for (sampling::Word i = 0; i < pilot.count; ++i)
		{
			const auto [x, y] = f(internal::unit(pilot.stream, i));
			if (!values.add(linalg::make_vec(double(x), double(y))))
				return std::unexpected(Error::non_finite);
		}
		const auto& sum = values.central_sum();
		if (!(sum(1, 1) > 0))
			return std::unexpected(Error::invalid_design);
		auto result = controlled(stream, n, Control{integral, sum(0, 1) / sum(1, 1)}, f);
		if (result)
		{
			result->pilot_calls = pilot.count;
			result->calls += pilot.count;
		}
		return result;
	}
} // namespace almond::math::monte_carlo
