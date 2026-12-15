#pragma once

#include <array>
#include <cassert>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>

#include "almond/math/core/detail/logical_indices.hpp"
#include "almond/math/core/element.hpp"

namespace almond::math::numeric
{
	template <typename Space>
	class Mask
	{
	public:
		using space_type = Space;
		using shape_type = space_traits<Space>::shape_type;

		[[nodiscard]] constexpr auto at(this auto& self, const Index<shape_type::rank>& index) noexcept
			-> decltype(auto)
		{
			std::size_t offset = 0;
			for (std::size_t axis = 0; axis < shape_type::rank; ++axis)
			{
				const auto coordinate = index.at(axis);
				const auto extent = shape_type::extents.at(axis);
				assert(coordinate < extent);
				offset = (offset * extent) + coordinate;
			}
			return self.values_.at(offset);
		}

		[[nodiscard]] friend constexpr auto operator~(Mask value) noexcept -> Mask
		{
			for (auto& coefficient : value.values_)
			{
				coefficient = !coefficient;
			}
			return value;
		}

		[[nodiscard]] friend constexpr auto operator&(Mask lhs, const Mask& rhs) noexcept -> Mask
		{
			return lhs.combine(rhs, std::logical_and<>{});
		}

		[[nodiscard]] friend constexpr auto operator|(Mask lhs, const Mask& rhs) noexcept -> Mask
		{
			return lhs.combine(rhs, std::logical_or<>{});
		}

		[[nodiscard]] friend constexpr auto operator^(Mask lhs, const Mask& rhs) noexcept -> Mask
		{
			return lhs.combine(rhs, std::not_equal_to<>{});
		}

	private:
		template <typename Predicate>
		[[nodiscard]] constexpr auto combine(const Mask& rhs, Predicate predicate) noexcept -> Mask
		{
			std::size_t offset = 0;
			for (auto& coefficient : values_)
			{
				coefficient = predicate(coefficient, rhs.values_.at(offset));
				++offset;
			}
			return *this;
		}

		std::array<bool, shape_type::size> values_{};
	};

	namespace mask_detail
	{
		template <auto Predicate>
		struct Comparison
		{
			template <typename First, typename... Rest>
			requires detail::SameCoefficientOperands<First, Rest...> &&
			         std::invocable<decltype(Predicate), detail::coefficient_type_t<First>,
			                        detail::coefficient_type_t<Rest>...>
			[[nodiscard]] constexpr auto operator()(const First& first, const Rest&... rest) const noexcept
			{
				using Value = detail::first_element_t<First, Rest...>;
				if constexpr (std::same_as<Value, void>)
				{
					return Predicate(first, rest...);
				}
				else
				{
					Mask<typename Value::space_type> mask;
					detail::visit_indices(Value::shape_type::extents,
					                      [&](const auto& index)
					                      {
											  mask.at(index) = Predicate(detail::logical_coefficient(first, index),
											                             detail::logical_coefficient(rest, index)...);
											  return true;
										  });
					return mask;
				}
			}
		};
	} // namespace mask_detail

	inline constexpr mask_detail::Comparison<std::equal_to<>{}> equal;
	inline constexpr mask_detail::Comparison<std::not_equal_to<>{}> not_equal;
	inline constexpr mask_detail::Comparison<std::less<>{}> less_than;
	inline constexpr mask_detail::Comparison<std::less_equal<>{}> less_equal;
	inline constexpr mask_detail::Comparison<std::greater<>{}> greater_than;
	inline constexpr mask_detail::Comparison<std::greater_equal<>{}> greater_equal;
	inline constexpr mask_detail::Comparison<[](auto x)
	                                         {
												 return std::isfinite(x);
											 }>
		is_finite;
	inline constexpr mask_detail::Comparison<[](auto x)
	                                         {
												 return std::isnan(x);
											 }>
		is_nan;
	inline constexpr mask_detail::Comparison<[](auto x)
	                                         {
												 return std::isinf(x);
											 }>
		is_inf;
	inline constexpr mask_detail::Comparison<[]<detail::SupportedCoefficient T>(T a, T b, T tolerance)
	                                         {
												 return std::isfinite(a) && std::isfinite(b) &&
												        std::isfinite(tolerance) && tolerance >= 0 &&
												        std::abs(a - b) <= tolerance;
											 }>
		near_equal;

	template <detail::StorageCoefficient T>
	[[nodiscard]] constexpr auto select(bool mask, T yes, std::same_as<T> auto no) noexcept -> T
	{
		return mask ? yes : no;
	}

	template <typename Space, typename Yes, typename No>
	requires detail::SameCoefficientOperands<Yes, No> &&
	         (std::same_as<Yes, Element<Space, detail::coefficient_type_t<Yes>>> ||
	          std::same_as<Yes, detail::coefficient_type_t<Yes>>) &&
	         (std::same_as<No, Element<Space, detail::coefficient_type_t<Yes>>> ||
	          std::same_as<No, detail::coefficient_type_t<Yes>>)
	[[nodiscard]] constexpr auto select(const Mask<Space>& mask, const Yes& yes, const No& no) noexcept
	{
		Element<Space, detail::coefficient_type_t<Yes>> output;
		detail::visit_indices(Mask<Space>::shape_type::extents,
		                      [&](const auto& index)
		                      {
								  output.at(index) = mask.at(index) ? detail::logical_coefficient(yes, index) :
								                                      detail::logical_coefficient(no, index);
								  return true;
							  });
		return output;
	}
} // namespace almond::math::numeric
