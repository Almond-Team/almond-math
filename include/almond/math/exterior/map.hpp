#pragma once

#include "almond/math/exterior/contraction.hpp"

namespace almond::math::exterior
{
	/// Apply the induced map directly, without materializing the matrix of all minors.
	template <typename V, typename W, std::size_t K, ExteriorCoefficient T>
	requires UnitCoefficient<T>
	[[nodiscard]] constexpr auto pushforward(const linalg::LinearMap<V, W, T>& map, const KVector<V, K, T>& x) noexcept
	{
		return basis::image(map, x);
	}

	template <typename V, typename W, std::size_t K, ExteriorCoefficient T>
	requires UnitCoefficient<T>
	[[nodiscard]] constexpr auto pullback(const linalg::LinearMap<V, W, T>& map, const Form<W, K, T>& x) noexcept
	{
		return basis::image(linalg::dual_map(map), x);
	}

	/// Explicit matrix with one column per source blade, in increasing mask order.
	template <std::size_t K, typename V, typename W, ExteriorCoefficient T>
	requires(UnitCoefficient<T> && K <= space_traits<V>::dimension && K <= space_traits<W>::dimension)
	[[nodiscard]] constexpr auto induced(const linalg::LinearMap<V, W, T>& map) noexcept
		-> linalg::LinearMap<PowerSpace<V, K>, PowerSpace<W, K>, T>
	{
		linalg::LinearMap<PowerSpace<V, K>, PowerSpace<W, K>, T> result;
		if constexpr (K == 2 && SubtractableCoefficient<T>)
		{
			// Outer axis is the more significant bit of the ordered pair.
			for (std::size_t j = 1, col = 0; j < space_traits<V>::dimension; ++j)
				for (std::size_t i = 0; i < j; ++i, ++col)
					for (std::size_t s = 1, row = 0; s < space_traits<W>::dimension; ++s)
						for (std::size_t r = 0; r < s; ++r, ++row)
							result(row, col) = map(r, i) * map(s, j) - map(r, j) * map(s, i);
			return result;
		}
		for (std::size_t j = 0; j < PowerSpace<V, K>::size; ++j)
		{
			const auto image = basis::column_wedge(map, *axes<V, K>(j));
			for (std::size_t i = 0; i < PowerSpace<W, K>::size; ++i)
				result(i, j) = basis::component(image, i);
		}
		return result;
	}
} // namespace almond::math::exterior
