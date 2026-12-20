#pragma once

#include <tuple>
#include <type_traits>
#include <utility>

#include "almond/math/spaces/dual.hpp"

namespace almond::math
{
	namespace tensor
	{
		template <CoordinateSpace... Factors>
		struct ProductSpace
		{
			using factors = std::tuple<Factors...>;
			template <std::size_t I>
			using factor = std::tuple_element_t<I, factors>;
		};
	} // namespace tensor

	template <CoordinateSpace... F>
	struct space_traits<tensor::ProductSpace<F...>>
	{
		using shape_type = Shape<space_traits<F>::dimension...>;
		static constexpr std::size_t dimension = shape_type::size;
	};
	template <CoordinateSpace... F>
	inline constexpr bool enable_coordinates<tensor::ProductSpace<F...>> = true;

	template <CoordinateSpace... F>
	struct dual_space<tensor::ProductSpace<F...>> : std::type_identity<tensor::ProductSpace<dual_t<F>...>> {};

	namespace detail
	{
		template <typename V>
		struct factors_of : std::type_identity<std::tuple<V>> {};
		template <typename... F>
		struct factors_of<tensor::ProductSpace<F...>> : std::type_identity<std::tuple<F...>> {};
		template <typename Tuple>
		struct product_of;
		template <typename... F>
		struct product_of<std::tuple<F...>> : std::type_identity<tensor::ProductSpace<F...>> {};
	} // namespace detail

	/// Canonical tensor product, preserving the original order of all nested factors.
	template <CoordinateSpace... F>
	using TensorProduct = typename detail::product_of<decltype(std::tuple_cat(
		std::declval<typename detail::factors_of<F>::type>()...))>::type;
} // namespace almond::math
