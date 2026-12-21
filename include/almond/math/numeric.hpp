#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <numbers>
#include <optional>
#include <utility>

#include "almond/math/core/conversion.hpp"
#include "almond/math/core/detail/logical_indices.hpp"
#include "almond/math/core/element.hpp"
#include "almond/math/core/numeric_error.hpp"
#include "almond/math/numeric/detail/rsqrt_native.hpp"
#include "almond/math/numeric/mask.hpp"

namespace almond::math::numeric
{
	inline constexpr detail::CoefficientOperation<std::plus<>{}, true> add;
	inline constexpr detail::CoefficientOperation<std::minus<>{}, true> subtract;
	inline constexpr detail::CoefficientOperation<std::negate<>{}, true> negate;
	inline constexpr detail::CoefficientOperation<std::multiplies<>{}, true> multiply;
	inline constexpr detail::CoefficientOperation<std::divides<>{}, true> divide;

	inline constexpr detail::CoefficientOperation<[](auto value)
	                                              {
													  return decltype(value){1} / value;
												  }>
		reciprocal;
	inline constexpr detail::CoefficientOperation<[](auto value)
	                                              {
													  return value * value;
												  }>
		square;
	inline constexpr detail::CoefficientOperation<[](auto a, auto b, auto c)
	                                              {
													  return std::fma(a, b, c);
												  }>
		fma;

	inline constexpr detail::CoefficientOperation<[](auto x)
	                                              {
													  using std::sin;
													  return sin(x);
												  },
	                                              true>
		sin;
	inline constexpr detail::CoefficientOperation<[](auto x)
	                                              {
													  using std::cos;
													  return cos(x);
												  },
	                                              true>
		cos;
	inline constexpr detail::CoefficientOperation<[](auto x)
	                                              {
													  return std::tan(x);
												  }>
		tan;
	inline constexpr detail::CoefficientOperation<[](auto x)
	                                              {
													  return std::asin(x);
												  }>
		asin;
	inline constexpr detail::CoefficientOperation<[](auto x)
	                                              {
													  return std::acos(x);
												  }>
		acos;
	inline constexpr detail::CoefficientOperation<[](auto x)
	                                              {
													  return std::atan(x);
												  }>
		atan;
	inline constexpr detail::CoefficientOperation<[](auto x)
	                                              {
													  using std::sqrt;
													  return sqrt(x);
												  },
	                                              true>
		sqrt;
	inline constexpr detail::CoefficientOperation<[](auto x)
	                                              {
													  return std::cbrt(x);
												  }>
		cbrt;
	inline constexpr detail::CoefficientOperation<[](auto x)
	                                              {
													  using std::exp;
													  return exp(x);
												  },
	                                              true>
		exp;
	inline constexpr detail::CoefficientOperation<[](auto x)
	                                              {
													  return std::exp2(x);
												  }>
		exp2;
	inline constexpr detail::CoefficientOperation<[](auto x)
	                                              {
													  using std::log;
													  return log(x);
												  },
	                                              true>
		log;
	inline constexpr detail::CoefficientOperation<[](auto x)
	                                              {
													  return std::log2(x);
												  }>
		log2;
	inline constexpr detail::CoefficientOperation<[](auto x)
	                                              {
													  return std::log10(x);
												  }>
		log10;
	inline constexpr detail::CoefficientOperation<[](auto x)
	                                              {
													  return std::log1p(x);
												  }>
		log1p;
	inline constexpr detail::CoefficientOperation<[](auto x)
	                                              {
													  return std::expm1(x);
												  }>
		expm1;

	inline constexpr detail::CoefficientOperation<[](auto y, auto x)
	                                              {
													  return std::atan2(y, x);
												  }>
		atan2;
	inline constexpr detail::CoefficientOperation<[](auto x, auto y)
	                                              {
													  return std::hypot(x, y);
												  }>
		hypot;
	inline constexpr detail::CoefficientOperation<[](auto base, auto exponent)
	                                              {
													  return std::pow(base, exponent);
												  }>
		pow;

	template <typename Value>
	requires detail::CompatibleCoefficients<Value>
	[[nodiscard]] auto sin_cos(const Value& angle) noexcept
	{
		return std::pair{numeric::sin(angle), numeric::cos(angle)};
	}

	inline constexpr detail::CoefficientOperation<[]<typename T>(T x)
	                                              {
													  return x * (std::numbers::pi_v<T> / T{180});
												  }>
		radians;
	inline constexpr detail::CoefficientOperation<[]<typename T>(T x)
	                                              {
													  return x * (T{180} / std::numbers::pi_v<T>);
												  }>
		degrees;

	/// Integer exponentiation with an exponent shared by all coefficients.
	template <typename Value>
	requires detail::SmoothCoefficient<detail::coefficient_type_t<Value>>
	[[nodiscard]] constexpr auto powi(const Value& base, int exponent) noexcept
	{
		return detail::transform_coefficients(
			[exponent]<typename T>(T value)
			{
				auto remaining = static_cast<unsigned>(exponent);
				if (exponent < 0)
				{
					remaining = 0U - remaining;
					value = T{1} / value;
				}
				T result{1};
				for (; remaining != 0; remaining >>= 1)
				{
					if ((remaining & 1U) != 0)
					{
						result = result * value;
					}
					if (remaining > 1)
					{
						value = value * value;
					}
				}
				return result;
			},
			base);
	}

	namespace scalar_detail
	{
		template <bool Minimum, typename T>
		[[nodiscard]] constexpr auto extreme(T a, T b) noexcept -> T
		{
			if (std::isnan(a) || std::isnan(b))
			{
				return std::numeric_limits<T>::quiet_NaN();
			}
			if (a == T{} && b == T{})
			{
				const auto negative =
					Minimum ? (std::signbit(a) || std::signbit(b)) : (std::signbit(a) && std::signbit(b));
				return negative ? -T{} : T{};
			}
			return Minimum ? std::min(a, b) : std::max(a, b);
		}

		template <typename T>
		[[nodiscard]] constexpr auto clamp(T value, T lower, T upper) noexcept -> T
		{
			if (!(lower <= upper))
			{
				return std::numeric_limits<T>::quiet_NaN();
			}
			return extreme<true>(extreme<false>(value, lower), upper);
		}

		template <typename T>
		[[nodiscard]] constexpr auto inverse_lerp(T a, T b, T value) noexcept -> T
		{
			if (a == b)
			{
				return std::numeric_limits<T>::quiet_NaN();
			}
			const auto width = b - a;
			const auto delta = value - a;
			if (std::isfinite(width) && (std::isfinite(delta) || std::abs(width) <= T{1}))
			{
				return delta / width;
			}
			// Halving an overflowing difference keeps the quotient representable.
			return ((value * T{0.5}) - (a * T{0.5})) / ((b * T{0.5}) - (a * T{0.5}));
		}
	} // namespace scalar_detail

	inline constexpr detail::CoefficientOperation<[](auto x)
	                                              {
													  return std::abs(x);
												  }>
		abs;
	inline constexpr detail::CoefficientOperation<[](auto x)
	                                              {
													  return std::floor(x);
												  }>
		floor;
	inline constexpr detail::CoefficientOperation<[](auto x)
	                                              {
													  return std::ceil(x);
												  }>
		ceil;
	inline constexpr detail::CoefficientOperation<[](auto x)
	                                              {
													  return std::trunc(x);
												  }>
		trunc;
	inline constexpr detail::CoefficientOperation<[](auto x)
	                                              {
													  return std::round(x);
												  }>
		round;
	inline constexpr detail::CoefficientOperation<[]<typename T>(T x)
	                                              {
													  if (x == T{} || std::isnan(x))
													  {
														  return x;
													  }
													  return std::copysign(T{1}, x);
												  }>
		sign;
	inline constexpr detail::CoefficientOperation<[](auto a, auto b)
	                                              {
													  return scalar_detail::extreme<true>(a, b);
												  }>
		min;
	inline constexpr detail::CoefficientOperation<[](auto a, auto b)
	                                              {
													  return scalar_detail::extreme<false>(a, b);
												  }>
		max;
	inline constexpr detail::CoefficientOperation<[](auto x, auto a, auto b)
	                                              {
													  return scalar_detail::clamp(x, a, b);
												  }>
		clamp;
	inline constexpr detail::CoefficientOperation<[]<typename T>(T x)
	                                              {
													  return scalar_detail::clamp(x, T{}, T{1});
												  }>
		saturate;
	inline constexpr detail::CoefficientOperation<[]<typename T>(T x)
	                                              {
													  if (!std::isfinite(x))
													  {
														  return x;
													  }
													  const auto magnitude = std::abs(x);
													  const auto lower = std::floor(magnitude);
													  const auto fraction = magnitude - lower;
													  const bool up =
														  fraction > T{0.5} ||
														  (fraction == T{0.5} && std::fmod(lower, T{2}) != T{});
													  return std::copysign(lower + static_cast<T>(up), x);
												  }>
		round_even;
	inline constexpr detail::CoefficientOperation<[](auto x)
	                                              {
													  return x - std::floor(x);
												  }>
		fract;
	inline constexpr detail::CoefficientOperation<[](auto x, auto divisor)
	                                              {
													  return std::fmod(x, divisor);
												  }>
		fmod;
	inline constexpr detail::CoefficientOperation<[]<typename T>(T x, T divisor)
	                                              {
													  if (!std::isfinite(divisor))
													  {
														  return std::numeric_limits<T>::quiet_NaN();
													  }
													  const auto remainder = std::fmod(x, divisor);
													  if (remainder == T{})
													  {
														  return std::copysign(T{}, divisor);
													  }
													  return (remainder < T{} && divisor > T{}) ||
													                 (remainder > T{} && divisor < T{}) ?
													             remainder + divisor :
													             remainder;
												  }>
		mod;
	inline constexpr detail::CoefficientOperation<[]<typename T>(T edge, T x)
	                                              {
													  if (std::isnan(edge) || std::isnan(x))
													  {
														  return std::numeric_limits<T>::quiet_NaN();
													  }
													  return x < edge ? T{} : T{1};
												  }>
		step;
	inline constexpr detail::CoefficientOperation<[]<typename T>(T lower, T upper, T x)
	                                              {
													  if (!(lower < upper) || !std::isfinite(lower) ||
													      !std::isfinite(upper))
													  {
														  return std::numeric_limits<T>::quiet_NaN();
													  }
													  const auto t = scalar_detail::inverse_lerp(
														  lower, upper, scalar_detail::clamp(x, lower, upper));
													  return (t * t) * (T{3} - (T{2} * t));
												  }>
		smoothstep;
	inline constexpr detail::CoefficientOperation<[](auto a, auto b, auto t)
	                                              {
													  return std::lerp(a, b, t);
												  }>
		lerp;
	inline constexpr auto mix = lerp;
	inline constexpr detail::CoefficientOperation<[](auto a, auto b, auto x)
	                                              {
													  return scalar_detail::inverse_lerp(a, b, x);
												  }>
		inverse_lerp;
	inline constexpr detail::CoefficientOperation<[](auto a, auto b, auto c, auto d, auto x)
	                                              {
													  return std::lerp(c, d, scalar_detail::inverse_lerp(a, b, x));
												  }>
		remap;
	inline constexpr detail::CoefficientOperation<[]<typename T>(T a, T b, T c, T d, T x)
	                                              {
													  const auto t = scalar_detail::inverse_lerp(a, b, x);
													  return std::lerp(c, d, scalar_detail::clamp(t, T{}, T{1}));
												  }>
		remap_clamped;

	namespace scalar_detail
	{
		template <auto Function, auto Domain, bool Integral = false>
		struct CheckedOperation
		{
			template <typename First, typename... Rest>
			requires detail::SameCoefficientOperands<First, Rest...> &&
			         (Integral == detail::IntegralCoefficient<detail::coefficient_type_t<First>>) &&
			         std::invocable<decltype(Function), detail::coefficient_type_t<First>,
			                        detail::coefficient_type_t<Rest>...>
			[[nodiscard]] constexpr auto operator()(const First& first, const Rest&... rest) const noexcept
			{
				using Output = detail::first_element_t<First, Rest...>;
				if constexpr (std::same_as<Output, void>)
				{
					return scalar(first, rest...);
				}
				else
				{
					using Shape = typename Output::shape_type;
					using Error = CoefficientError<Shape::rank>;
					using Result = std::expected<Output, Error>;
					Output value;
					std::optional<Error> error;
					detail::visit_indices(Shape::extents,
					                      [&](const auto& index)
					                      {
											  const auto result = scalar(detail::logical_coefficient(first, index),
											                             detail::logical_coefficient(rest, index)...);
											  if (!result)
											  {
												  error = Error{result.error(), index};
												  return false;
											  }
											  value.at(index) = *result;
											  return true;
										  });
					if (error)
					{
						return Result{std::unexpected{*error}};
					}
					return Result{value};
				}
			}

		private:
			template <typename T, typename... Rest>
			[[nodiscard]] static constexpr auto scalar(T first, Rest... rest) noexcept -> std::expected<T, NumericError>
			{
				if (!(std::isfinite(first) && ... && std::isfinite(rest)))
				{
					return std::unexpected(NumericError::non_finite);
				}
				if (const auto error = Domain(first, rest...))
				{
					return std::unexpected(*error);
				}
				const auto output = Function(first, rest...);
				if (!std::isfinite(output))
				{
					return std::unexpected(NumericError::out_of_range);
				}
				return output;
			}
		};

		[[nodiscard]] constexpr auto invalid_if(bool condition) noexcept -> std::optional<NumericError>
		{
			if (condition)
			{
				return NumericError::invalid_argument;
			}
			return std::nullopt;
		}

		inline constexpr auto positive_domain = [](auto x)
		{
			return invalid_if(x <= 0);
		};
	} // namespace scalar_detail

	inline constexpr scalar_detail::CheckedOperation<divide,
	                                                 [](auto, auto divisor) -> std::optional<NumericError>
	                                                 {
														 if (divisor == 0)
														 {
															 return NumericError::zero_divisor;
														 }
														 return std::nullopt;
													 }>
		try_divide;
	inline constexpr scalar_detail::CheckedOperation<sqrt,
	                                                 [](auto x)
	                                                 {
														 return scalar_detail::invalid_if(x < 0);
													 }>
		try_sqrt;
	inline constexpr scalar_detail::CheckedOperation<cbrt,
	                                                 [](auto)
	                                                 {
														 return std::optional<NumericError>{};
													 }>
		try_cbrt;
	inline constexpr scalar_detail::CheckedOperation<log, scalar_detail::positive_domain> try_log;
	inline constexpr scalar_detail::CheckedOperation<log2, scalar_detail::positive_domain> try_log2;
	inline constexpr scalar_detail::CheckedOperation<log10, scalar_detail::positive_domain> try_log10;
	inline constexpr scalar_detail::CheckedOperation<log1p,
	                                                 [](auto x)
	                                                 {
														 return scalar_detail::invalid_if(x <= -1);
													 }>
		try_log1p;
	inline constexpr scalar_detail::CheckedOperation<clamp,
	                                                 [](auto, auto a, auto b)
	                                                 {
														 return scalar_detail::invalid_if(a > b);
													 }>
		try_clamp;
	inline constexpr scalar_detail::CheckedOperation<smoothstep,
	                                                 [](auto a, auto b, auto)
	                                                 {
														 return scalar_detail::invalid_if(a >= b);
													 }>
		try_smoothstep;
	inline constexpr scalar_detail::CheckedOperation<inverse_lerp,
	                                                 [](auto a, auto b, auto)
	                                                 {
														 return scalar_detail::invalid_if(a == b);
													 }>
		try_inverse_lerp;
	inline constexpr scalar_detail::CheckedOperation<remap,
	                                                 [](auto a, auto b, auto, auto, auto)
	                                                 {
														 return scalar_detail::invalid_if(a == b);
													 }>
		try_remap;
	inline constexpr scalar_detail::CheckedOperation<remap_clamped,
	                                                 [](auto a, auto b, auto, auto, auto)
	                                                 {
														 return scalar_detail::invalid_if(a == b);
													 }>
		try_remap_clamped;

	enum class RsqrtPolicy
	{
		precise,
		portable_estimate,
		native_estimate,
	};

	namespace scalar_detail
	{
		template <typename T>
		[[nodiscard]] auto reciprocal_sqrt(T value) noexcept -> T
		{
			return T{1} / std::sqrt(value);
		}

		template <typename T>
		[[nodiscard]] auto portable_rsqrt(T value) noexcept -> T
		{
			if constexpr (sizeof(T) == sizeof(std::uint32_t) && std::numeric_limits<T>::is_iec559 &&
			              std::numeric_limits<T>::digits == 24 && std::numeric_limits<T>::max_exponent == 128)
			{
				if (value >= std::numeric_limits<T>::min() && value <= std::numeric_limits<T>::max())
				{
					// Seed tuned for binary32, followed by one Newton step.
					constexpr std::uint32_t seed = 0x5F375A86U;
					const auto estimate = std::bit_cast<T>(seed - (std::bit_cast<std::uint32_t>(value) >> 1U));
					const auto scaled = (value * estimate) * estimate;
					return estimate * (T{1.5} - (T{0.5} * scaled));
				}
			}
			return reciprocal_sqrt(value);
		}

		[[nodiscard]] inline auto native_rsqrt(float value) noexcept -> float
		{
#if defined(_M_X64) || defined(__SSE__) || (defined(_M_IX86_FP) && _M_IX86_FP >= 1)
			return normal_rsqrt_input(value) ? sse_rsqrt(value) : reciprocal_sqrt(value);
#else
			return portable_rsqrt(value);
#endif
		}
	} // namespace scalar_detail

	template <typename Value>
	requires detail::CompatibleCoefficients<Value>
	[[nodiscard]] auto rsqrt(const Value& value) noexcept
	{
		using T = detail::coefficient_type_t<Value>;
		return detail::transform_coefficients(scalar_detail::reciprocal_sqrt<T>, value);
	}

	template <typename Value>
	requires detail::CompatibleCoefficients<Value> && std::same_as<detail::coefficient_type_t<Value>, float>
	[[nodiscard]] auto rsqrt(const Value& value, RsqrtPolicy policy) noexcept
	{
		if (policy == RsqrtPolicy::portable_estimate)
		{
			return detail::transform_coefficients(scalar_detail::portable_rsqrt<float>, value);
		}
		if (policy == RsqrtPolicy::native_estimate)
		{
			return detail::transform_coefficients(scalar_detail::native_rsqrt, value);
		}
		return rsqrt(value);
	}

	inline constexpr scalar_detail::CheckedOperation<[](auto x)
	                                                 {
														 return scalar_detail::reciprocal_sqrt(x);
													 },
	                                                 scalar_detail::positive_domain>
		try_rsqrt;

	namespace reduction_detail
	{
		template <typename Range>
		requires requires { Range::shape_type::extents; }
		[[nodiscard]] constexpr auto extents(const Range&) noexcept
		{
			return Range::shape_type::extents;
		}

		template <typename Range>
		requires requires(const Range& range) { range.extents(); }
		[[nodiscard]] constexpr auto extents(const Range& range) noexcept
		{
			return range.extents();
		}

		template <typename Range>
		using IndexType = decltype(extents(std::declval<const Range&>()));

		template <typename Range>
		concept IndexedRange = requires(const Range& range, const IndexType<Range>& index) { range.at(index); };

		template <typename Range>
		using Coefficient =
			std::remove_cvref_t<decltype(std::declval<const Range&>().at(std::declval<IndexType<Range>>()))>;

		template <bool Reverse, IndexedRange Range, typename Predicate>
		[[nodiscard]] constexpr auto find(const Range& range, Predicate predicate) -> std::optional<IndexType<Range>>
		{
			std::optional<IndexType<Range>> found;
			detail::visit_indices<Reverse>(extents(range),
			                               [&](const auto& index)
			                               {
											   if (!std::invoke(predicate, range.at(index)))
											   {
												   return true;
											   }
											   found = index;
											   return false;
										   });
			return found;
		}

		inline constexpr auto truth = [](bool value)
		{
			return value;
		};

		template <typename Range>
		concept NumericRange = IndexedRange<Range> && detail::SupportedCoefficient<Coefficient<Range>>;

		template <IndexedRange Range, typename T, typename Operation>
		[[nodiscard]] constexpr auto fold(const Range& range, T initial, Operation operation) -> T
		{
			detail::visit_indices(extents(range),
			                      [&](const auto& index)
			                      {
									  initial = operation(initial, range.at(index));
									  return true;
								  });
			return initial;
		}

		template <bool Minimum, NumericRange Range>
		[[nodiscard]] constexpr auto extremum_index(const Range& range) -> std::optional<IndexType<Range>>
		{
			using T = Coefficient<Range>;
			std::optional<IndexType<Range>> found;
			T best{};
			detail::visit_indices(extents(range),
			                      [&](const auto& index)
			                      {
									  const T value = range.at(index);
									  if (!found || std::isnan(value) || (Minimum ? value < best : value > best))
									  {
										  found = index;
										  best = value;
									  }
									  return !std::isnan(best);
								  });
			return found;
		}

		template <bool Minimum, NumericRange Range>
		[[nodiscard]] constexpr auto extremum_value(const Range& range) -> std::optional<Coefficient<Range>>
		{
			using T = Coefficient<Range>;
			return fold(range, std::optional<T>{},
			            [](std::optional<T> best, T value) -> std::optional<T>
			            {
							if (best)
							{
								return scalar_detail::extreme<Minimum>(*best, value);
							}
							return value;
						});
		}
	} // namespace reduction_detail

	/// Sum in logical order. Conversion to A must preserve the computation type's range and precision.
	template <typename A, reduction_detail::IndexedRange Range>
	requires AccumulatesInto<reduction_detail::Coefficient<Range>, A>
	[[nodiscard]] constexpr auto sum_as(const Range& range) -> A
	{
		using C = compute_t<reduction_detail::Coefficient<Range>>;
		return reduction_detail::fold(range, coefficient_traits<A>::zero(),
		                              [](A total, const auto& value)
		                              {
										  return total + A{static_cast<C>(value)};
									  });
	}

	/// Promote both inputs before multiplication. Only vectors in the same Euclidean space participate.
	template <typename A, typename Space, typename T>
	requires detail::is_vector_space<Space> && AccumulatesInto<T, A> && MultiplicativeCoefficient<A>
	[[nodiscard]] constexpr auto dot_as(const Element<Space, T>& lhs, const Element<Space, T>& rhs) -> A
	{
		using C = compute_t<T>;
		A result = coefficient_traits<A>::zero();
		for (std::size_t i = 0; i < space_traits<Space>::dimension; ++i)
			result = result + A{static_cast<C>(lhs[i])} * A{static_cast<C>(rhs[i])};
		return result;
	}

	template <reduction_detail::IndexedRange Range>
	requires AccumulatesInto<reduction_detail::Coefficient<Range>, accumulator_t<reduction_detail::Coefficient<Range>>>
	[[nodiscard]] constexpr auto sum_wide(const Range& range)
	{
		return sum_as<accumulator_t<reduction_detail::Coefficient<Range>>>(range);
	}

	template <typename Space, typename T>
	requires detail::is_vector_space<Space> && AccumulatesInto<T, accumulator_t<T>> &&
	         MultiplicativeCoefficient<accumulator_t<T>>
	[[nodiscard]] constexpr auto dot_wide(const Element<Space, T>& lhs, const Element<Space, T>& rhs)
	{
		return dot_as<accumulator_t<T>>(lhs, rhs);
	}

	template <reduction_detail::IndexedRange Range, typename Predicate>
	[[nodiscard]] constexpr auto first_of(const Range& range, Predicate predicate)
	{
		return reduction_detail::find<false>(range, predicate);
	}

	template <reduction_detail::IndexedRange Range, typename Predicate>
	[[nodiscard]] constexpr auto last_of(const Range& range, Predicate predicate)
	{
		return reduction_detail::find<true>(range, predicate);
	}

	template <reduction_detail::IndexedRange Range, typename Predicate>
	[[nodiscard]] constexpr auto any_of(const Range& range, Predicate predicate) -> bool
	{
		return first_of(range, predicate).has_value();
	}

	template <reduction_detail::IndexedRange Range, typename Predicate>
	[[nodiscard]] constexpr auto none_of(const Range& range, Predicate predicate) -> bool
	{
		return !any_of(range, predicate);
	}

	template <reduction_detail::IndexedRange Range, typename Predicate>
	[[nodiscard]] constexpr auto all_of(const Range& range, Predicate predicate) -> bool
	{
		return none_of(range,
		               [&](const auto& value)
		               {
						   return !std::invoke(predicate, value);
					   });
	}

	template <reduction_detail::IndexedRange Range, typename Predicate>
	[[nodiscard]] constexpr auto count_true(const Range& range, Predicate predicate) -> std::size_t
	{
		return reduction_detail::fold(range, std::size_t{},
		                              [&](std::size_t count, const auto& value)
		                              {
										  return count + static_cast<std::size_t>(bool(std::invoke(predicate, value)));
									  });
	}

	template <typename Space>
	[[nodiscard]] constexpr auto first_of(const Mask<Space>& mask) noexcept
	{
		return first_of(mask, reduction_detail::truth);
	}

	template <typename Space>
	[[nodiscard]] constexpr auto last_of(const Mask<Space>& mask) noexcept
	{
		return last_of(mask, reduction_detail::truth);
	}

	template <typename Space>
	[[nodiscard]] constexpr auto any_of(const Mask<Space>& mask) noexcept -> bool
	{
		return any_of(mask, reduction_detail::truth);
	}

	template <typename Space>
	[[nodiscard]] constexpr auto none_of(const Mask<Space>& mask) noexcept -> bool
	{
		return none_of(mask, reduction_detail::truth);
	}

	template <typename Space>
	[[nodiscard]] constexpr auto all_of(const Mask<Space>& mask) noexcept -> bool
	{
		return all_of(mask, reduction_detail::truth);
	}

	template <typename Space>
	[[nodiscard]] constexpr auto count_true(const Mask<Space>& mask) noexcept -> std::size_t
	{
		return count_true(mask, reduction_detail::truth);
	}

	template <reduction_detail::NumericRange Range>
	[[nodiscard]] constexpr auto sum(const Range& range)
	{
		return reduction_detail::fold(range, reduction_detail::Coefficient<Range>{}, std::plus<>{});
	}

	template <reduction_detail::NumericRange Range>
	[[nodiscard]] constexpr auto product(const Range& range)
	{
		return reduction_detail::fold(range, reduction_detail::Coefficient<Range>{1}, std::multiplies<>{});
	}

	template <reduction_detail::NumericRange Range>
	[[nodiscard]] constexpr auto min_component(const Range& range)
	{
		return reduction_detail::extremum_value<true>(range);
	}

	template <reduction_detail::NumericRange Range>
	[[nodiscard]] constexpr auto max_component(const Range& range)
	{
		return reduction_detail::extremum_value<false>(range);
	}

	template <reduction_detail::NumericRange Range>
	[[nodiscard]] constexpr auto argmin(const Range& range)
	{
		return reduction_detail::extremum_index<true>(range);
	}

	template <reduction_detail::NumericRange Range>
	[[nodiscard]] constexpr auto argmax(const Range& range)
	{
		return reduction_detail::extremum_index<false>(range);
	}
} // namespace almond::math::numeric
