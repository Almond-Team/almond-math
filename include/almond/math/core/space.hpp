#pragma once

#include <cstddef>

#include "almond/math/core/shape.hpp"

namespace almond::math
{
	/// A vector space with an ordered basis identified by its dimension and tag.
	template <std::size_t Dimension, typename Tag = void>
	requires(Dimension != 0)
	struct VectorSpace {};

	template <typename Tag = void>
	struct ScalarSpace {};

	template <typename ShapeType, typename Tag = void>
	requires detail::is_shape<ShapeType>
	struct TensorSpace {};

	/// Specializations declare a space's dimension and logical coefficient shape.
	template <typename Space>
	struct space_traits;

	template <std::size_t Dimension, typename Tag>
	struct space_traits<VectorSpace<Dimension, Tag>>
	{
		static constexpr std::size_t dimension = Dimension;
		using shape_type = Shape<Dimension>;
	};

	template <typename Tag>
	struct space_traits<ScalarSpace<Tag>>
	{
		using shape_type = Shape<>;
		static constexpr std::size_t dimension = 1;
	};

	template <typename ShapeType, typename Tag>
	struct space_traits<TensorSpace<ShapeType, Tag>>
	{
		using shape_type = ShapeType;
		static constexpr std::size_t dimension = ShapeType::size;
	};

	namespace detail
	{
		template <typename>
		inline constexpr bool is_vector_space = false;

		template <std::size_t Dimension, typename Tag>
		inline constexpr bool is_vector_space<VectorSpace<Dimension, Tag>> = true;
	} // namespace detail
} // namespace almond::math
