#pragma once

#include <algorithm>
#include <cmath>
#include <expected>
#include <limits>
#include <numeric>
#include <optional>

#include "almond/math/core/coefficient_traits.hpp"
#include "almond/math/core/numeric_error.hpp"

namespace almond::math::numbers
{
	/// A closed subset of the real line. Infinite endpoints denote unboundedness.
	template <detail::SupportedCoefficient T>
	class Interval
	{
		static constexpr T infinity = std::numeric_limits<T>::infinity();
		T lo_ = infinity, hi_ = -infinity;
		constexpr Interval(T lo, T hi) noexcept : lo_(lo), hi_(hi) {}

	public:
		using value_type = T;
		constexpr Interval() noexcept = default;
		[[nodiscard]] static constexpr auto whole() noexcept -> Interval
		{
			return {-infinity, infinity};
		}
		[[nodiscard]] static constexpr auto make(T lo, T hi) noexcept -> std::expected<Interval, NumericError>
		{
			if (lo != lo || hi != hi)
				return std::unexpected(NumericError::non_finite);
			if (lo > hi || lo == infinity || hi == -infinity)
				return std::unexpected(NumericError::invalid_argument);
			return Interval{lo, hi};
		}
		[[nodiscard]] static constexpr auto point(T value) noexcept
		{
			return make(value, value);
		}
		[[nodiscard]] constexpr auto empty() const noexcept -> bool
		{
			return lo_ > hi_;
		}
		[[nodiscard]] constexpr auto bounded() const noexcept -> bool
		{
			return !empty() && lo_ != -infinity && hi_ != infinity;
		}
		[[nodiscard]] constexpr auto singleton() const noexcept -> bool
		{
			return lo_ == hi_;
		}
		/// The empty interval has sentinel bounds +infinity, -infinity.
		[[nodiscard]] constexpr auto lower() const noexcept -> T
		{
			return lo_;
		}
		[[nodiscard]] constexpr auto upper() const noexcept -> T
		{
			return hi_;
		}
		[[nodiscard]] constexpr auto contains(T x) const noexcept -> bool
		{
			return x > -infinity && x < infinity && lo_ <= x && x <= hi_;
		}
		[[nodiscard]] constexpr auto width() const noexcept -> std::optional<T>
		{
			if (empty())
				return {};
			return hi_ - lo_;
		}
		[[nodiscard]] constexpr auto midpoint() const noexcept -> std::optional<T>
		{
			if (!bounded())
				return {};
			return std::midpoint(lo_, hi_);
		}
		[[nodiscard]] constexpr auto radius() const noexcept -> std::optional<T>
		{
			if (empty())
				return {};
			if (!bounded())
				return infinity;
			return std::midpoint(-lo_, hi_);
		}
		[[nodiscard]] constexpr auto overlaps(Interval other) const noexcept -> bool
		{
			return !empty() && !other.empty() && lo_ <= other.hi_ && other.lo_ <= hi_;
		}
		[[nodiscard]] constexpr auto intersection(Interval other) const noexcept -> Interval
		{
			if (!overlaps(other))
				return {};
			return {std::max(lo_, other.lo_), std::min(hi_, other.hi_)};
		}
		[[nodiscard]] constexpr auto hull(Interval other) const noexcept -> Interval
		{
			return {std::min(lo_, other.lo_), std::max(hi_, other.hi_)};
		}
		[[nodiscard]] constexpr auto operator==(const Interval&) const noexcept -> bool = default;
	};
} // namespace almond::math::numbers
