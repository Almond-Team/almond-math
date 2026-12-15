#pragma once

#include <array>
#include <concepts>
#include <cstddef>

#include "almond/math/ga/multivector.hpp"

namespace almond::math::ga
{
	struct Pga3Basis
	{
		/// e0, e1, e2, e3.
		static constexpr std::array entries{0, 1, 1, 1};
	};

	struct Cga3Basis
	{
		/// e1, e2, e3, e+, e-.
		static constexpr std::array entries{1, 1, 1, 1, -1};
	};

	template <typename Basis, typename Frame>
	requires(std::same_as<Basis, Pga3Basis> || std::same_as<Basis, Cga3Basis>)
	struct OrderedCliffordSpace {};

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
		using euclidean_space = VectorSpace<3, Frame>;
	};

	template <typename Basis, typename Frame>
	struct space_traits<ga::OrderedCliffordSpace<Basis, Frame>>
	{
		static constexpr std::size_t dimension = algebra_traits<ga::OrderedCliffordSpace<Basis, Frame>>::blade_count;
		using shape_type = Shape<dimension>;
	};
} // namespace almond::math
