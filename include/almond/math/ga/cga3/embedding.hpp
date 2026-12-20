#pragma once
#include "almond/math/exterior/map.hpp"
#include "almond/math/ga/cga3/coordinates.hpp"
#include "almond/math/ga/homogeneous.hpp"
#include "almond/math/ga/pga3/primitives.hpp"

namespace almond::math::ga::cga3
{
	/// Embed PGA generators as e0 -> -n_infinity and ei -> ei, preserving exterior degree.
	template <std::size_t K, typename T, typename F, std::size_t... M>
	requires(((algebra_traits<Pga3<F>>::blade_grade(M) == K) && ...))
	[[nodiscard]] constexpr auto embed_pga(const SparseMV<Pga3<F>, T, M...>& value) noexcept
	{
		linalg::LinearMap<VectorSpace<4, F>, VectorSpace<5, F>, T> map;
		map(3, 0) = map(4, 0) = -1;
		for (std::size_t j = 0; j < 3; ++j)
			map(j, j + 1) = 1;
		return embed_exterior<Cga3<F>>(exterior::pushforward(map, exterior_part<K>(value)));
	}
	template <typename T, typename F>
	[[nodiscard]] auto lift_finite(const pga3::Point<T, F>& value) noexcept
	{
		return value.cartesian()
		    .and_then(
				[](auto p)
				{
					return Point<T, F>::make(p);
				})
		    .and_then(
				[](auto p)
				{
					return up(p);
				});
	}
} // namespace almond::math::ga::cga3
