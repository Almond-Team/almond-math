#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <limits>

#include "almond/math/core/algebra_traits.hpp"
#include "almond/math/core/shape.hpp"
#include "almond/math/core/space.hpp"

namespace almond::math::ga
{
	/// Ordered squares of mutually orthogonal generators. Reserve a bit for the blade count.
	template <int... Squares>
	requires(sizeof...(Squares) > 0 && sizeof...(Squares) < std::numeric_limits<std::size_t>::digits &&
	         ((Squares == 1 || Squares == -1 || Squares == 0) && ...))
	struct DiagonalMetric
	{
		static constexpr std::array entries{Squares...};
	};

	namespace detail
	{
		template <typename>
		inline constexpr bool is_diagonal_metric = false;

		template <int... Squares>
		inline constexpr bool is_diagonal_metric<DiagonalMetric<Squares...>> = true;
	} // namespace detail

	/// Identifies an algebra by its ordered vector basis and metric.
	template <typename V, typename Metric>
	requires(almond::math::detail::is_vector_space<V> && detail::is_diagonal_metric<Metric> &&
	         space_traits<V>::dimension == Metric::entries.size())
	struct CliffordSpace {};
} // namespace almond::math::ga

namespace almond::math
{

	namespace detail
	{
		template <typename V, typename Metric>
		struct CliffordBasisTraits
		{
			using base_space = V;
			using metric_type = Metric;
			static constexpr std::size_t vector_dimension = space_traits<V>::dimension;
			static_assert(vector_dimension < std::numeric_limits<std::size_t>::digits);
			static constexpr std::size_t blade_count = std::size_t{1} << vector_dimension;

			/// Axis is the zero-based position of a generator in the ordered basis.
			/// It must be less than vector_dimension.
			[[nodiscard]] static constexpr auto vector_mask(std::size_t axis) noexcept -> std::size_t
			{
				return std::size_t{1} << axis;
			}

			/// The number of generators in a blade. The mask must be less than blade_count.
			[[nodiscard]] static constexpr auto blade_grade(std::size_t mask) noexcept -> std::size_t
			{
				return static_cast<std::size_t>(std::popcount(mask));
			}
		};
	} // namespace detail

	/// Legacy three-dimensional slots are 1, e1, e2, e12, e3, e13, e23, e123.
	template <typename V, typename Metric>
	struct algebra_traits<ga::CliffordSpace<V, Metric>> : detail::CliffordBasisTraits<V, Metric> {};

	template <typename V, typename Metric>
	struct space_traits<ga::CliffordSpace<V, Metric>>
	{
		static constexpr std::size_t dimension = algebra_traits<ga::CliffordSpace<V, Metric>>::blade_count;
		using shape_type = Shape<dimension>;
	};
} // namespace almond::math
