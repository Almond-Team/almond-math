#pragma once
#include "almond/math/gs/conditional_spatial.hpp"
#include "almond/math/interpolation/bspline.hpp"

namespace almond::math::gs
{
	enum class Lifetime
	{
		constant,
		gaussian,
		interval,
		smooth,
		spline
	};
	template <class T>
	struct TimeRange
	{
		T first, last;
		bool include_first, include_last, exact;
		[[nodiscard]] bool contains(T t) const noexcept
		{
			return (t > first || (include_first && t == first)) && (t < last || (include_last && t == last));
		}
	};

	template <class T>
	struct Visibility
	{
		Lifetime profile = Lifetime::constant;
		// Gaussian: center and standard deviation. Other bounded profiles: start and end.
		T first{}, second{1}, fade{};
		const interpolation::BSpline<T, 1>* curve{};
		GaussianClock<T> clock{};
		[[nodiscard]] auto valid() const -> bool
		{
			if (!std::isfinite(first) || !std::isfinite(second) || !std::isfinite(fade) ||
			    !std::isfinite(clock.epoch_seconds) || !(clock.units_per_second > 0) ||
			    !std::isfinite(clock.units_per_second))
				return false;
			switch (profile)
			{
				case Lifetime::constant:
					return true;
				case Lifetime::gaussian:
					return second > 0;
				case Lifetime::interval:
					return second > first;
				case Lifetime::smooth:
					return fade > 0 && fade <= (second - first) / 2;
				case Lifetime::spline:
					return curve != nullptr;
			}
			return false;
		}
		[[nodiscard]] auto operator()(T seconds) const -> std::expected<T, NumericError>
		{
			if (!valid() || !std::isfinite(seconds))
				return std::unexpected(NumericError::invalid_argument);
			const auto encoded = clock.encode(seconds);
			if (!encoded)
				return std::unexpected(encoded.error());
			const auto t = (*encoded)[0];
			switch (profile)
			{
				case Lifetime::constant:
					return T(1);
				case Lifetime::gaussian:
					{
						auto z = (t - first) / second;
						return std::exp(-z * z / 2);
					}
				case Lifetime::interval:
					return T(t >= first && t < second);
				case Lifetime::smooth:
					{
						auto x = std::clamp(std::min(t - first, second - t) / fade, T(0), T(1));
						return x * x * (3 - 2 * x);
					}
				case Lifetime::spline:
					{
						if (t < curve->lower() || t > curve->upper())
							return T(0);
						auto v = curve->evaluate(t);
						if (!v)
							return std::unexpected(v.error());
						auto x = (*v)[0];
						if (!(x >= 0 && x <= 1))
							return std::unexpected(NumericError::out_of_range);
						return x;
					}
			}
			return std::unexpected(NumericError::invalid_argument);
		}
		[[nodiscard]] auto active_bounds(T threshold) const -> std::expected<TimeRange<T>, NumericError>
		{
			if (!valid() || !(threshold > 0 && threshold < 1))
				return std::unexpected(NumericError::invalid_argument);
			auto inf = std::numeric_limits<T>::infinity();
			auto physical = [&](T u)
			{
				return clock.epoch_seconds + u / clock.units_per_second;
			};
			switch (profile)
			{
				case Lifetime::constant:
					return TimeRange<T>{-inf, inf, false, false, true};
				case Lifetime::gaussian:
					{
						auto r = second * std::sqrt(-2 * std::log(threshold));
						return TimeRange<T>{physical(first - r), physical(first + r), false, false, true};
					}
				case Lifetime::interval:
					return TimeRange<T>{physical(first), physical(second), true, false, true};
				case Lifetime::smooth:
					return TimeRange<T>{physical(first), physical(second), false, false, false};
				case Lifetime::spline:
					return TimeRange<T>{physical(curve->lower()), physical(curve->upper()), true, true, false};
			}
			return std::unexpected(NumericError::invalid_argument);
		}
	};
} // namespace almond::math::gs
