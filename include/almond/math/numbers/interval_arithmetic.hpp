#pragma once

#include <array>
#include <cmath>
#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
#endif

#include "almond/math/core/fp_environment.hpp"
#include "almond/math/numbers/interval.hpp"

namespace almond::math::interval
{
	using numbers::Interval;
	template <class T>
	using Result = std::expected<Interval<T>, NumericError>;

	using fp::supported;

	namespace bounds
	{
		template <class T>
		inline constexpr T inf = std::numeric_limits<T>::infinity();
		template <class T>
		struct Pair
		{
			T lo, hi;
		};
		template <class T>
		auto outward(T value) noexcept -> Pair<T>
		{
			return {std::nextafter(value, -inf<T>), std::nextafter(value, inf<T>)};
		}
		template <class T>
		auto sum(T x, T y) noexcept -> Pair<T>
		{
			if (x == 0)
				return {y, y};
			if (y == 0)
				return {x, x};
			if (x == -y)
				return {0, 0};
			const volatile T rounded = x + y;
			return outward(T(rounded));
		}
		template <class T>
		auto product(T x, T y) noexcept -> Pair<T>
		{
			if (x == 0 || y == 0)
				return {0, 0};
			if (x == 1)
				return {y, y};
			if (y == 1)
				return {x, x};
			if (x == -1)
				return {-y, -y};
			if (y == -1)
				return {-x, -x};
			const volatile T rounded = x * y;
			auto r = outward(T(rounded));
			if ((x < 0) == (y < 0))
				r.lo = std::max(T{}, r.lo);
			else
				r.hi = std::min(T{}, r.hi);
			return r;
		}
		template <class T, class Operation>
		auto corners(Interval<T> a, Interval<T> b, Operation op) noexcept -> Result<T>
		{
			T lo = inf<T>, hi = -inf<T>;
			for (T x : {a.lower(), a.upper()})
				for (T y : {b.lower(), b.upper()})
				{
					const auto v = op(x, y);
					lo = std::min(lo, v.lo);
					hi = std::max(hi, v.hi);
				}
			return Interval<T>::make(lo, hi);
		}
	} // namespace bounds

	template <class T>
	[[nodiscard]] auto add(Interval<T> a, Interval<T> b) noexcept -> Result<T>
	{
		if (a.empty() || b.empty())
			return Interval<T>{};
		if (!supported())
			return std::unexpected(NumericError::unavailable);
		return Interval<T>::make(bounds::sum(a.lower(), b.lower()).lo, bounds::sum(a.upper(), b.upper()).hi);
	}
	template <class T>
	[[nodiscard]] auto subtract(Interval<T> a, Interval<T> b) noexcept -> Result<T>
	{
		if (a.empty() || b.empty())
			return Interval<T>{};
		if (!supported())
			return std::unexpected(NumericError::unavailable);
		return Interval<T>::make(bounds::sum(a.lower(), -b.upper()).lo, bounds::sum(a.upper(), -b.lower()).hi);
	}
	template <class T>
	[[nodiscard]] auto multiply(Interval<T> a, Interval<T> b) noexcept -> Result<T>
	{
		if (a.empty() || b.empty())
			return Interval<T>{};
		if (!supported())
			return std::unexpected(NumericError::unavailable);
		return bounds::corners(a, b, bounds::product<T>);
	}

	namespace bounds
	{
		// Divisor is positive. A zero lower endpoint represents an open limit.
		template <class T>
		auto ratio(T x, T y) noexcept -> Pair<T>
		{
			if (x == 0 || y == inf<T>)
				return {0, 0};
			if (y == 0 || std::isinf(x))
			{
				const T value = std::copysign(inf<T>, x);
				return {value, value};
			}
			if (y == 1)
				return {x, x};
			const volatile T rounded = x / y;
			auto pair = outward(T(rounded));
			if (x > 0)
				pair.lo = std::max(T{}, pair.lo);
			else
				pair.hi = std::min(T{}, pair.hi);
			return pair;
		}
		template <class T>
		auto positive_division(T lo, T hi, T near_zero, T far_end) noexcept -> Result<T>
		{
			return Interval<T>::make(ratio(lo, lo < 0 ? near_zero : far_end).lo,
			                         ratio(hi, hi > 0 ? near_zero : far_end).hi);
		}
	} // namespace bounds
	template <class T>
	struct Components
	{
		std::array<Interval<T>, 2> parts{};
		std::size_t count{};
		bool has_nonzero_divisors{};
	};

	template <class T>
	[[nodiscard]] auto divide_split(Interval<T> a, Interval<T> b) noexcept -> std::expected<Components<T>, NumericError>
	{
		if (!supported())
			return std::unexpected(NumericError::unavailable);
		Components<T> result;
		result.has_nonzero_divisors = b.lower() < 0 || b.upper() > 0;
		if (a.empty() || !result.has_nonzero_divisors)
			return result;
		if (b.lower() < 0)
		{
			auto left = bounds::positive_division(-a.upper(), -a.lower(), std::max(T{}, -b.upper()), -b.lower());
			if (!left)
				return std::unexpected(left.error());
			result.parts.at(result.count++) = *left;
		}
		if (b.upper() > 0)
		{
			auto right = bounds::positive_division(a.lower(), a.upper(), std::max(T{}, b.lower()), b.upper());
			if (!right)
				return std::unexpected(right.error());
			result.parts.at(result.count++) = *right;
		}
		auto& [first, second] = result.parts;
		if (result.count == 2)
		{
			if (first.lower() > second.lower())
				std::swap(first, second);
			if (first.overlaps(second))
			{
				first = first.hull(second);
				second = {};
				--result.count;
			}
		}
		return result;
	}

	template <class T>
	[[nodiscard]] auto divide(Interval<T> a, Interval<T> b) noexcept -> Result<T>
	{
		if (a.empty() || b.empty())
			return Interval<T>{};
		if (!supported())
			return std::unexpected(NumericError::unavailable);
		if (b.contains(T{}))
			return std::unexpected(NumericError::zero_divisor);
		if (b.upper() < 0)
			return bounds::positive_division(-a.upper(), -a.lower(), -b.upper(), -b.lower());
		return bounds::positive_division(a.lower(), a.upper(), b.lower(), b.upper());
	}

	template <class T>
	[[nodiscard]] auto absolute(Interval<T> a) noexcept -> Result<T>
	{
		if (a.empty())
			return a;
		if (!supported())
			return std::unexpected(NumericError::unavailable);
		const T low = std::abs(a.lower()), high = std::abs(a.upper());
		return Interval<T>::make(a.contains(0) ? T{} : std::min(low, high), std::max(low, high));
	}
	namespace bounds
	{
		template <class T>
		auto magnitude_power(T x, unsigned n) noexcept -> Pair<T>
		{
			Pair<T> result{1, 1}, factor{x, x};
			while (n)
			{
				if (n & 1u)
					result = {product(result.lo, factor.lo).lo, product(result.hi, factor.hi).hi};
				n >>= 1;
				if (n)
					factor = {product(factor.lo, factor.lo).lo, product(factor.hi, factor.hi).hi};
			}
			return result;
		}
		template <class T>
		auto root(T x) noexcept -> Pair<T>
		{
			if (x == 0 || x == 1 || std::isinf(x))
				return {x, x};
#if defined(_M_X64) || defined(__SSE2__)
			if constexpr (std::same_as<T, float>)
				return outward(_mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x))));
			else
				return outward(_mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x))));
#else
			// Not reachable until a backend has been qualified by supported().
			return {T{}, inf<T>};
#endif
		}
	} // namespace bounds
	template <class T>
	[[nodiscard]] auto powi(Interval<T> a, int exponent) noexcept -> Result<T>
	{
		if (a.empty())
			return a;
		if (!supported())
			return std::unexpected(NumericError::unavailable);
		if (!exponent)
			return Interval<T>::point(1);
		auto n = static_cast<unsigned>(exponent);
		if (exponent < 0)
		{
			auto inverse = divide(*Interval<T>::point(1), a);
			if (!inverse)
				return std::unexpected(inverse.error());
			a = *inverse;
			n = 0u - n;
		}
		if (!(n & 1u))
			a = *absolute(a);
		const auto lo = bounds::magnitude_power(std::abs(a.lower()), n);
		const auto hi = bounds::magnitude_power(std::abs(a.upper()), n);
		return Interval<T>::make(a.lower() < 0 ? -lo.hi : lo.lo, a.upper() < 0 ? -hi.lo : hi.hi);
	}
	template <class T>
	[[nodiscard]] auto square(Interval<T> a) noexcept -> Result<T>
	{
		return powi(a, 2);
	}

	template <class T>
	[[nodiscard]] auto sqrt(Interval<T> a) noexcept -> Result<T>
	{
		if (a.empty())
			return a;
		if (!supported())
			return std::unexpected(NumericError::unavailable);
		if (a.lower() < 0)
			return std::unexpected(NumericError::invalid_argument);
		return Interval<T>::make(bounds::root(a.lower()).lo, bounds::root(a.upper()).hi);
	}

	enum class Relation
	{
		less,
		less_equal,
		equal,
		not_equal,
		greater_equal,
		greater
	};
	enum class Certainty
	{
		never,
		possible,
		certain,
		empty,
		unavailable
	};
	enum class Sign
	{
		negative,
		zero,
		positive,
		unknown,
		empty,
		unavailable
	};
	[[nodiscard]] constexpr auto certainly(Certainty c) noexcept -> bool
	{
		return c == Certainty::certain;
	}
	[[nodiscard]] constexpr auto possibly(Certainty c) noexcept -> bool
	{
		return certainly(c) || c == Certainty::possible;
	}

	template <class T>
	[[nodiscard]] auto compare(Interval<T> a, Relation relation, Interval<T> b) noexcept -> Certainty
	{
		if (!supported())
			return Certainty::unavailable;
		if (a.empty() || b.empty())
			return Certainty::empty;
		const auto classify = [](bool all, bool any)
		{
			return all ? Certainty::certain : any ? Certainty::possible : Certainty::never;
		};
		switch (relation)
		{
			case Relation::greater:
				std::swap(a, b);
				[[fallthrough]];
			case Relation::less:
				return classify(a.upper() < b.lower(), a.lower() < b.upper());
			case Relation::greater_equal:
				std::swap(a, b);
				[[fallthrough]];
			case Relation::less_equal:
				return classify(a.upper() <= b.lower(), a.lower() <= b.upper());
			case Relation::equal:
				return classify(a.singleton() && a == b, a.overlaps(b));
			case Relation::not_equal:
				return classify(!a.overlaps(b), !a.singleton() || a != b);
		}
		return Certainty::unavailable;
	}

	template <class T>
	[[nodiscard]] auto sign(Interval<T> a) noexcept -> Sign
	{
		if (!supported())
			return Sign::unavailable;
		if (a.empty())
			return Sign::empty;
		if (a.lower() > 0)
			return Sign::positive;
		if (a.upper() < 0)
			return Sign::negative;
		return a.singleton() ? Sign::zero : Sign::unknown;
	}
} // namespace almond::math::interval
