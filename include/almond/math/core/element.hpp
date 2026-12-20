#pragma once

#include <concepts>
#include <cstddef>
#include <functional>
#include <span>
#include <type_traits>

#include "almond/math/core/coefficient_traits.hpp"
#include "almond/math/core/coefficients.hpp"
#include "almond/math/core/shape.hpp"
#include "almond/math/core/space.hpp"

namespace almond::math
{
	/// An owning value whose coefficient indices follow the space's ordered basis.
	template <typename Space, detail::StorageCoefficient T>
	requires detail::is_shape<typename space_traits<Space>::shape_type>
	class Element
	{
	public:
		using space_type = Space;
		using coefficient_type = T;
		using shape_type = space_traits<Space>::shape_type;

		/// Access to the underlying packed coefficients.
		[[nodiscard]] constexpr auto coefficients(this auto&& self) noexcept -> auto&
		{
			return self.coefficients_;
		}

		[[nodiscard]] constexpr auto operator[](this auto&& self, std::size_t index) noexcept -> decltype(auto)
		requires(shape_type::rank == 1)
		{
			// Coefficients checks the index in debug builds.
			// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
			return self.coefficients_[index];
		}

		[[nodiscard]] constexpr auto operator()(this auto&& self, std::size_t row, std::size_t column) noexcept
			-> decltype(auto)
		requires(shape_type::rank == 2)
		{
			return self.coefficients_(row, column);
		}

		[[nodiscard]] constexpr auto at(this auto&& self, const Index<shape_type::rank>& index) noexcept
			-> decltype(auto)
		{
			return self.coefficients_.at(index);
		}

	private:
		Coefficients<T, shape_type> coefficients_{};
	};

	namespace detail
	{
		template <typename Value>
		inline constexpr bool is_element = false;

		template <typename Space, StorageCoefficient T>
		inline constexpr bool is_element<Element<Space, T>> = true;

		template <typename Value>
		struct coefficient_type_of : std::type_identity<Value> {};

		template <typename Space, StorageCoefficient T>
		struct coefficient_type_of<Element<Space, T>> : std::type_identity<T> {};

		template <typename Value>
		using coefficient_type_t = typename coefficient_type_of<Value>::type;

		template <typename...>
		struct first_element : std::type_identity<void> {};

		template <typename First, typename... Rest>
		struct first_element<First, Rest...>
		    : std::conditional_t<is_element<First>, std::type_identity<First>, first_element<Rest...>> {};

		template <typename... Values>
		using first_element_t = typename first_element<Values...>::type;

		template <typename Value, typename... Rest>
		concept SameCoefficientOperands =
			StorageCoefficient<coefficient_type_t<Value>> &&
			(std::same_as<coefficient_type_t<Value>, coefficient_type_t<Rest>> && ...) &&
			((!is_element<Rest> || std::same_as<Rest, first_element_t<Value, Rest...>>) && ...);

		template <typename Value, typename... Rest>
		concept CompatibleCoefficients =
			SupportedCoefficient<coefficient_type_t<Value>> && SameCoefficientOperands<Value, Rest...>;

		template <typename Value>
		[[nodiscard]] constexpr auto packed_coefficient(const Value& value, std::size_t offset) noexcept
		{
			if constexpr (is_element<Value>)
			{
				const auto coefficients = std::span{value.coefficients().data(), Value::shape_type::size};
				// The caller bounds the offset by the shared shape.
				// NOLINTNEXTLINE(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access)
				return coefficients[offset];
			}
			else
			{
				return value;
			}
		}

		template <typename Value, std::size_t Rank>
		[[nodiscard]] constexpr auto logical_coefficient(const Value& value, const Index<Rank>& index) noexcept
		{
			if constexpr (is_element<Value>)
			{
				return value.at(index);
			}
			else
			{
				return value;
			}
		}

		template <typename Function, typename First, typename... Rest>
		requires SameCoefficientOperands<First, Rest...> && ValueCoefficient<coefficient_type_t<First>>
		[[nodiscard]] constexpr auto transform_coefficients(Function function, const First& first,
		                                                    const Rest&... rest) noexcept
		{
			using Output = first_element_t<First, Rest...>;
			if constexpr (std::same_as<Output, void>)
			{
				return function(first, rest...);
			}
			else
			{
				Output result;
				std::size_t offset = 0;
				for (auto& coefficient : std::span{result.coefficients().data(), Output::shape_type::size})
				{
					coefficient = function(packed_coefficient(first, offset), packed_coefficient(rest, offset)...);
					++offset;
				}
				return result;
			}
		}

		template <typename T>
		concept SmoothCoefficient =
			SupportedCoefficient<T> || (ValueCoefficient<T> && requires { requires coefficient_traits<T>::smooth; });
		template <auto Function, bool Smooth = false>
		struct CoefficientOperation
		{
			template <typename First, typename... Rest>
			requires(CompatibleCoefficients<First, Rest...> ||
			         (Smooth && SmoothCoefficient<coefficient_type_t<First>> &&
			          SameCoefficientOperands<First, Rest...>)) &&
			        std::invocable<decltype(Function), coefficient_type_t<First>, coefficient_type_t<Rest>...>
			[[nodiscard]] constexpr auto operator()(const First& first, const Rest&... rest) const noexcept
			{
				return transform_coefficients(Function, first, rest...);
			}
		};
	} // namespace detail

	/// Adds the corresponding coefficients of two values in the same space.
	template <typename Space, AdditiveCoefficient T>
	[[nodiscard]] constexpr auto operator+(const Element<Space, T>& lhs, const Element<Space, T>& rhs) noexcept
		-> Element<Space, T>
	{
		return detail::transform_coefficients(std::plus<>{}, lhs, rhs);
	}

	template <typename Space, SubtractableCoefficient T>
	[[nodiscard]] constexpr auto operator-(const Element<Space, T>& lhs, const Element<Space, T>& rhs) noexcept
		-> Element<Space, T>
	{
		return detail::transform_coefficients(std::minus<>{}, lhs, rhs);
	}

	template <typename Space, NegatableCoefficient T>
	[[nodiscard]] constexpr auto operator-(const Element<Space, T>& value) noexcept -> Element<Space, T>
	{
		return detail::transform_coefficients(std::negate<>{}, value);
	}

	/// Multiplies each coefficient by a scalar of the same type.
	template <typename Space, MultiplicativeCoefficient T>
	[[nodiscard]] constexpr auto scale(const Element<Space, T>& value, std::same_as<T> auto factor) noexcept
		-> Element<Space, T>
	{
		return detail::transform_coefficients(std::multiplies<>{}, value, factor);
	}

	template <typename Space, MultiplicativeCoefficient T>
	[[nodiscard]] constexpr auto operator*(const Element<Space, T>& value, std::same_as<T> auto factor) noexcept
	{
		return scale(value, factor);
	}

	template <typename Space, MultiplicativeCoefficient T>
	[[nodiscard]] constexpr auto operator*(std::same_as<T> auto factor, const Element<Space, T>& value) noexcept
	{
		return detail::transform_coefficients(std::multiplies<>{}, factor, value);
	}

	template <typename Space, DivisibleCoefficient T>
	[[nodiscard]] constexpr auto operator/(const Element<Space, T>& value, std::same_as<T> auto divisor) noexcept
	{
		return detail::transform_coefficients(std::divides<>{}, value, divisor);
	}

	template <typename Space, AdditiveCoefficient T>
	constexpr auto operator+=(Element<Space, T>& lhs, const Element<Space, T>& rhs) noexcept -> Element<Space, T>&
	{
		return lhs = lhs + rhs;
	}

	template <typename Space, SubtractableCoefficient T>
	constexpr auto operator-=(Element<Space, T>& lhs, const Element<Space, T>& rhs) noexcept -> Element<Space, T>&
	{
		return lhs = lhs - rhs;
	}

	template <typename Space, MultiplicativeCoefficient T>
	constexpr auto operator*=(Element<Space, T>& value, std::same_as<T> auto factor) noexcept -> Element<Space, T>&
	{
		return value = value * factor;
	}

	template <typename Space, DivisibleCoefficient T>
	constexpr auto operator/=(Element<Space, T>& value, std::same_as<T> auto divisor) noexcept -> Element<Space, T>&
	{
		return value = value / divisor;
	}
} // namespace almond::math
