#pragma once

#include "almond/math/spaces/tensor_product.hpp"
#include "almond/math/tensor.hpp"
#include "almond/math/tensor/view.hpp"

namespace almond::math::tensor
{
	template <detail::ValueCoefficient T, CoordinateSpace... F>
	using Value = Element<TensorProduct<F...>, T>;

	/// Creates an owning typed value. borrow() is the zero-copy counterpart.
	template <CoordinateSpace... F, typename S, typename Tag, detail::ValueCoefficient T>
	requires std::same_as<typename space_traits<TensorProduct<F...>>::shape_type, S>
	[[nodiscard]] constexpr auto bind(const Element<TensorSpace<S, Tag>, T>& source) noexcept -> Value<T, F...>
	{
		Value<T, F...> result;
		result.coefficients() = source.coefficients();
		return result;
	}

	template <CoordinateSpace... F, detail::ValueCoefficient T>
	[[nodiscard]] constexpr auto view(Element<ProductSpace<F...>, T>& value) noexcept
	{
		return *View<T, F...>::make(
			std::span{value.coefficients().data(), space_traits<ProductSpace<F...>>::dimension});
	}
	template <CoordinateSpace... F, detail::ValueCoefficient T>
	[[nodiscard]] constexpr auto view(const Element<ProductSpace<F...>, T>& value) noexcept
	{
		return *View<const T, F...>::make(
			std::span{value.coefficients().data(), space_traits<ProductSpace<F...>>::dimension});
	}
	template <CoordinateSpace... F, detail::ValueCoefficient T>
	auto view(const Element<ProductSpace<F...>, T>&&) = delete;

	/// The left word occupies the low (fast) axes of packed coefficient storage.
	template <MultiplicativeCoefficient T, CoordinateSpace... L, CoordinateSpace... R>
	[[nodiscard]] constexpr auto product(const Element<ProductSpace<L...>, T>& left,
	                                     const Element<ProductSpace<R...>, T>& right) noexcept
	{
		Element<ProductSpace<L..., R...>, T> result;
		auto output =
			std::span{result.coefficients().data(), space_traits<ProductSpace<L..., R...>>::dimension}.begin();
		for (const auto& y : std::span{right.coefficients().data(), space_traits<ProductSpace<R...>>::dimension})
			for (const auto& x : std::span{left.coefficients().data(), space_traits<ProductSpace<L...>>::dimension})
				*output++ = x * y;
		return result;
	}

	template <UnitCoefficient T>
	[[nodiscard]] constexpr auto unit() noexcept -> Value<T>
	{
		Value<T> result;
		result.at({}) = coefficient_traits<T>::one();
		return result;
	}
} // namespace almond::math::tensor
