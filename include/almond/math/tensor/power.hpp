#pragma once

#include <cstddef>
#include <utility>

#include "almond/math/tensor/product.hpp"

namespace almond::math::tensor
{
	namespace powers
	{
		template <std::size_t, typename V>
		struct repeat : std::type_identity<V> {};
		template <typename V, typename Sequence>
		struct space;
		template <typename V, std::size_t... I>
		struct space<V, std::index_sequence<I...>>
		{
			using type = TensorProduct<typename repeat<I, V>::type...>;
		};
	} // namespace powers

	template <CoordinateSpace V, std::size_t K, detail::ValueCoefficient T = float>
	requires(checked_power(space_traits<V>::dimension, K).has_value())
	using Power = Element<typename powers::space<V, std::make_index_sequence<K>>::type, T>;
} // namespace almond::math::tensor
