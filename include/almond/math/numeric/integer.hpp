#pragma once

#include "almond/math/numeric.hpp"

namespace almond::math
{
	template <std::size_t Dimension, typename Tag = void>
	requires(Dimension >= 2 && Dimension <= 4)
	using ExtentVector = Element<VectorSpace<Dimension, Tag>, std::uint32_t>;

	template <std::size_t Dimension, typename Tag = void>
	requires(Dimension >= 2 && Dimension <= 4)
	using IndexVector = Element<VectorSpace<Dimension, Tag>, std::int32_t>;
} // namespace almond::math

namespace almond::math::numeric
{
	namespace integer_detail
	{
		template <typename T>
		using Wide = std::conditional_t<std::signed_integral<T>, std::int64_t, std::uint64_t>;

		template <detail::IntegralCoefficient T>
		[[nodiscard]] constexpr auto division_error(T value, T divisor) noexcept -> std::optional<NumericError>
		{
			if (divisor == 0)
			{
				return NumericError::zero_divisor;
			}
			if constexpr (std::signed_integral<T>)
			{
				if (value == std::numeric_limits<T>::min() && divisor == -1)
				{
					return NumericError::out_of_range;
				}
			}
			return std::nullopt;
		}

		template <detail::IntegralCoefficient To, detail::StorageCoefficient From>
		[[nodiscard]] auto index_cast(From value) noexcept -> std::expected<To, NumericError>
		{
			if constexpr (detail::IntegralCoefficient<From>)
			{
				if (!std::in_range<To>(value))
				{
					return std::unexpected(NumericError::out_of_range);
				}
			}
			else
			{
				const auto wide = static_cast<double>(value);
				if (!std::isfinite(wide))
				{
					return std::unexpected(NumericError::non_finite);
				}
				if (wide < static_cast<double>(std::numeric_limits<To>::min()) ||
				    wide > static_cast<double>(std::numeric_limits<To>::max()))
				{
					return std::unexpected(NumericError::out_of_range);
				}
				if (wide != std::trunc(wide))
				{
					return std::unexpected(NumericError::invalid_argument);
				}
			}
			return static_cast<To>(value);
		}

		template <auto Operation>
		inline constexpr auto overflow = []<detail::IntegralCoefficient T>(T a, T b) -> std::optional<NumericError>
		{
			if (!std::in_range<T>(Operation(static_cast<Wide<T>>(a), static_cast<Wide<T>>(b))))
			{
				return NumericError::out_of_range;
			}
			return std::nullopt;
		};
	} // namespace integer_detail

	inline constexpr scalar_detail::CheckedOperation<std::plus<>{}, integer_detail::overflow<std::plus<>{}>, true>
		try_integer_add;
	inline constexpr scalar_detail::CheckedOperation<std::minus<>{}, integer_detail::overflow<std::minus<>{}>, true>
		try_integer_subtract;
	inline constexpr scalar_detail::CheckedOperation<std::multiplies<>{}, integer_detail::overflow<std::multiplies<>{}>,
	                                                 true>
		try_integer_multiply;

	inline constexpr auto integer_division_domain = [](auto a, auto b)
	{
		return integer_detail::division_error(a, b);
	};
	inline constexpr scalar_detail::CheckedOperation<std::divides<>{}, integer_division_domain, true>
		try_integer_divide;
	inline constexpr scalar_detail::CheckedOperation<std::modulus<>{}, integer_division_domain, true>
		try_integer_remainder;
	inline constexpr scalar_detail::CheckedOperation<[]<typename T>(T a, T b)
	                                                 {
														 return (a / b) + static_cast<T>(a % b != 0);
													 },
	                                                 [](auto a, auto b) -> std::optional<NumericError>
	                                                 {
														 if (auto error = integer_detail::division_error(a, b))
														 {
															 return error;
														 }
														 return scalar_detail::invalid_if(a < 0 || b < 0);
													 },
	                                                 true>
		ceil_div;

	template <detail::IntegralCoefficient To, detail::StorageCoefficient From>
	[[nodiscard]] auto try_index_cast(From value) noexcept -> std::expected<To, NumericError>
	{
		return integer_detail::index_cast<To>(value);
	}

	template <detail::IntegralCoefficient To, typename Space, detail::StorageCoefficient From>
	[[nodiscard]] auto try_index_cast(const Element<Space, From>& value) noexcept
		-> std::expected<Element<Space, To>, CoefficientError<Element<Space, From>::shape_type::rank>>
	{
		using Shape = typename Element<Space, From>::shape_type;
		Element<Space, To> output;
		std::optional<CoefficientError<Shape::rank>> error;
		detail::visit_indices(Shape::extents,
		                      [&](const auto& index)
		                      {
								  const auto candidate = integer_detail::index_cast<To>(value.at(index));
								  if (!candidate)
								  {
									  error = CoefficientError<Shape::rank>{candidate.error(), index};
									  return false;
								  }
								  output.at(index) = *candidate;
								  return true;
							  });
		if (error)
		{
			return std::unexpected(*error);
		}
		return output;
	}
} // namespace almond::math::numeric
