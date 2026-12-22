#pragma once

#include <span>

#include "almond/math/dynamics/observations.hpp"
#include "almond/math/numbers/arithmetic.hpp"
#include "almond/math/polynomial/evaluate.hpp"

namespace almond::math::fractals
{
	enum class Method
	{
		newton,
		halley,
		nova
	};
	enum class Division
	{
		regular,
		small_derivative,
		small_denominator
	};

	template <class T>
	struct BasinOptions
	{
		Method method = Method::newton;
		T residual_tolerance = T{32} * std::numeric_limits<T>::epsilon();
		T division_tolerance = T{32} * std::numeric_limits<T>::epsilon();
		T classification_radius = std::sqrt(std::numeric_limits<T>::epsilon());
		std::size_t window = 8;
		T repeat_tolerance{};
		numbers::Complex<T> relaxation{1}, shift{};
	};

	template <class T>
	struct BasinResult
	{
		dynamics::Stop stop;
		dynamics::StepIndex index, transitions;
		Division division;
		std::optional<numbers::Complex<T>> last;
		std::optional<T> residual, ratio;
		std::optional<std::size_t> basin;
		std::optional<dynamics::Repeat> repeat;
	};

	/// The optional reference list is ordered. The closest point within the classification
	/// radius wins, with the smaller index breaking a tie.
	template <class T, polynomial::Power P>
	[[nodiscard]] auto classify_basin(const P& p, numbers::Complex<T> initial, dynamics::StepIndex limit,
	                                  const BasinOptions<T>& options = {},
	                                  std::span<const numbers::Complex<T>> references = {}) -> BasinResult<T>
	{
		using C = numbers::Complex<T>;
		using namespace dynamics;
		const auto norm = [](C z)
		{
			return std::hypot(z.real, z.imaginary);
		};
		const auto positive = [](T v)
		{
			return std::isfinite(v) && v >= 0;
		};
		const auto& o = options;
		const auto invalid = [&]
		{
			if (p.size() < 2 || !positive(o.residual_tolerance) || !positive(o.division_tolerance) ||
			    !positive(o.classification_radius) || !numbers::is_finite(o.shift) ||
			    !numbers::is_finite(o.relaxation) || (o.method == Method::nova && o.relaxation == C{}))
				return true;
			for (auto ref : references)
				if (!numbers::is_finite(ref))
					return true;
			for (std::size_t i = 0; i < p.size(); ++i)
				if (!numbers::is_finite(p[i]))
					return true;
			return false;
		};
		struct Point
		{
			C z, f, df, ddf;
			T residual;
			std::optional<T> ratio;
			auto operator==(const Point& other) const -> bool
			{
				return z == other.z;
			}
		};
		const auto point = [&](C z, std::optional<T> previous) -> Checked<Point>
		{
			if (!numbers::is_finite(z))
				return std::unexpected(Fault::nonfinite);
			const auto [f, df, ddf] = polynomial::derivatives<2>(p, z);
			const auto residual = norm(o.method == Method::nova ? o.relaxation * f - o.shift * df : f);
			if (!std::isfinite(residual))
				return std::unexpected(Fault::nonfinite);
			Point value{z, f, df, ddf, residual, {}};
			if (previous && *previous > 0 && std::isfinite(residual / *previous))
				value.ratio = residual / *previous;
			return value;
		};
		const Recurrence map{
			[&](C z, const BasinOptions<T>&, StepIndex) -> Checked<Point>
			{
				if (invalid())
					return std::unexpected(Fault::invalid_parameters);
				return point(z, {});
			},
			[&](const Point& s, const BasinOptions<T>&, StepIndex) -> Checked<Point>
			{
				const bool halley = o.method == Method::halley;
				const C denominator = halley ? T{2} * s.df * s.df - s.f * s.ddf : s.df;
				if (!numbers::is_finite(denominator))
					return std::unexpected(Fault::nonfinite);
				if (norm(denominator) <= o.division_tolerance)
					return std::unexpected(Fault::singular);
				const auto delta = numbers::try_solve_right(denominator, halley ? T{2} * s.f * s.df : s.f);
				if (!delta)
					return std::unexpected(Fault::nonfinite);
				return point(o.method == Method::nova ? s.z - o.relaxation * *delta + o.shift : s.z - *delta,
				             s.residual);
			}};
		const auto inspect = [&](const Point& state, StepIndex)
		{
			const bool pole = o.method == Method::nova && o.shift != C{} && norm(state.df) <= o.division_tolerance;
			return Criteria{!pole && state.residual <= o.residual_tolerance};
		};
		auto tracker = observe<Point>(
			{false, false, true, true, o.window, o.repeat_tolerance, o.window != 0},
			[](const Point& s)
			{
				return s.z;
			},
			[](const Point& s)
			{
				return s.residual;
			},
			[norm](const Point& a, const Point& b)
			{
				return norm(a.z - b.z);
			});
		const auto orbit = trace(map, initial, o, limit, inspect, std::move(tracker));
		BasinResult<T> result{orbit.stop,
		                      orbit.index,
		                      orbit.transitions,
		                      Division::regular,
		                      {},
		                      {},
		                      {},
		                      {},
		                      orbit.observations.repetition};
		if (orbit.stop == Stop::singular)
			result.division = o.method == Method::halley ? Division::small_denominator : Division::small_derivative;
		if (orbit.last)
		{
			result.last = orbit.last->z;
			result.residual = orbit.last->residual;
			result.ratio = orbit.last->ratio;
			if (orbit.stop == Stop::converged)
			{
				T best = o.classification_radius;
				for (std::size_t i = 0; i < references.size(); ++i)
				{
					const auto distance = norm(*result.last - references[i]);
					if (distance < best || (!result.basin && distance == best))
					{
						best = distance;
						result.basin = i;
					}
				}
			}
		}
		return result;
	}
} // namespace almond::math::fractals
