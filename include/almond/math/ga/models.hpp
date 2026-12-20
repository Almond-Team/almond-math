#pragma once

#include <array>
#include <concepts>
#include <cstddef>

#include "almond/math/ga/multivector.hpp"

namespace almond::math::ga
{
	/// Geometry model dimensions can differ from the length of the orthogonal basis.
	template <std::size_t EuclideanDimension, int... Squares>
	requires(EuclideanDimension > 0 && EuclideanDimension <= sizeof...(Squares) &&
	         requires { typename DiagonalMetric<Squares...>; })
	struct ModelBasis : DiagonalMetric<Squares...>
	{
		using metric = DiagonalMetric<Squares...>;
		static constexpr auto euclidean_dimension = EuclideanDimension;
	};
	struct Pga3Basis : ModelBasis<3, 0, 1, 1, 1> {};
	struct Cga3Basis : ModelBasis<3, 1, 1, 1, 1, -1> {};

	template <typename Basis, typename Frame>
	requires(detail::is_diagonal_metric<typename Basis::metric> && std::derived_from<Basis, typename Basis::metric> &&
	         Basis::entries == Basis::metric::entries && Basis::euclidean_dimension > 0 &&
	         Basis::euclidean_dimension <= Basis::entries.size())
	struct OrderedCliffordSpace {};

	struct Pga2Basis : ModelBasis<2, 0, 1, 1> {};
	struct Cga2Basis : ModelBasis<2, 1, 1, 1, -1> {};
	template <typename Frame = void>
	using Ega2 = CliffordSpace<VectorSpace<2, Frame>, DiagonalMetric<1, 1>>;
	template <typename Frame = void>
	using Ega4 = CliffordSpace<VectorSpace<4, Frame>, DiagonalMetric<1, 1, 1, 1>>;
	template <typename Frame = void>
	using Pga2 = OrderedCliffordSpace<Pga2Basis, Frame>;
	template <typename Frame = void>
	using Cga2 = OrderedCliffordSpace<Cga2Basis, Frame>;

	template <typename Frame = void>
	using Ega3 = CliffordSpace<VectorSpace<3, Frame>, DiagonalMetric<1, 1, 1>>;

	template <typename Frame = void>
	using Pga3 = OrderedCliffordSpace<Pga3Basis, Frame>;

	template <typename Frame = void>
	using Cga3 = OrderedCliffordSpace<Cga3Basis, Frame>;

	template <detail::CliffordAlgebra Algebra, almond::math::detail::SupportedCoefficient T = float>
	using DenseMV = Multivector<Algebra, T>;
} // namespace almond::math::ga

namespace almond::math
{
	template <typename Basis, typename Frame>
	struct algebra_traits<ga::OrderedCliffordSpace<Basis, Frame>>
	    : detail::CliffordBasisTraits<VectorSpace<Basis::entries.size(), Frame>, Basis>
	{
		using euclidean_space = VectorSpace<Basis::euclidean_dimension, Frame>;
	};

	template <typename Basis, typename Frame>
	struct space_traits<ga::OrderedCliffordSpace<Basis, Frame>>
	{
		static constexpr std::size_t dimension = algebra_traits<ga::OrderedCliffordSpace<Basis, Frame>>::blade_count;
		using shape_type = Shape<dimension>;
	};
} // namespace almond::math
