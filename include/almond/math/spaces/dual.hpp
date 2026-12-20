#pragma once

#include <concepts>
#include <cstddef>
#include <type_traits>

#include "almond/math/core/element.hpp"

namespace almond::math
{
	/// Explicit opt-in. A shape alone grants no linear or metric operations.
	template <typename Space>
	inline constexpr bool enable_coordinates = false;
	template <std::size_t N, typename Tag>
	inline constexpr bool enable_coordinates<VectorSpace<N, Tag>> = true;
	template <typename Tag>
	inline constexpr bool enable_coordinates<ScalarSpace<Tag>> = true;
	template <typename S, typename Tag>
	inline constexpr bool enable_coordinates<TensorSpace<S, Tag>> = detail::is_shape<S>;

	template <typename Space>
	concept CoordinateSpace = enable_coordinates<Space> && requires {
		typename space_traits<Space>::shape_type;
		requires detail::is_shape<typename space_traits<Space>::shape_type>;
		requires(space_traits<Space>::dimension == space_traits<Space>::shape_type::size);
	};

	namespace linalg
	{
		template <CoordinateSpace Space>
		struct DualSpace {};
	} // namespace linalg

	template <CoordinateSpace Space>
	struct space_traits<linalg::DualSpace<Space>> : space_traits<Space> {};
	template <CoordinateSpace Space>
	inline constexpr bool enable_coordinates<linalg::DualSpace<Space>> = true;

	template <CoordinateSpace Space>
	struct dual_space : std::type_identity<linalg::DualSpace<Space>> {};
	template <CoordinateSpace Space>
	struct dual_space<linalg::DualSpace<Space>> : std::type_identity<Space> {};
	template <CoordinateSpace Space>
	using dual_t = typename dual_space<Space>::type;

	namespace linalg
	{
		template <CoordinateSpace Space, detail::ValueCoefficient T>
		using Covector = Element<dual_t<Space>, T>;
	} // namespace linalg
} // namespace almond::math
