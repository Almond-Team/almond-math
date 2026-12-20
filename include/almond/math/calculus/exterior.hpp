#pragma once
#include "almond/math/exterior/map.hpp"

namespace almond::math::calculus
{
	/// Multilinearity differentiates each minor even where a rank-based factorization changes branch.
	template <std::size_t K, typename V, typename W, detail::SupportedCoefficient T>
	requires(K <= space_traits<V>::dimension && K <= space_traits<W>::dimension)
	[[nodiscard]] constexpr auto induced_jvp(const linalg::LinearMap<V, W, T>& a,
	                                         const linalg::LinearMap<V, W, T>& da) noexcept
	{
		using Source = exterior::PowerSpace<V, K>;
		using Target = exterior::PowerSpace<W, K>;
		linalg::LinearMap<Source, Target, T> result;
		for (std::size_t j = 0; j < Source::size; ++j)
		{
			const auto word = *exterior::axes<V, K>(j);
			auto term = a;
			for (auto axis : word)
			{
				linalg::set_column(term, axis, linalg::column(da, axis));
				const auto image = exterior::basis::column_wedge(term, word);
				for (std::size_t i = 0; i < Target::size; ++i)
					result(i, j) += exterior::basis::component(image, i);
				linalg::set_column(term, axis, linalg::column(a, axis));
			}
		}
		return result;
	}
	/// Trace pairing with a reverse map avoids identifying a space with its dual.
	template <std::size_t K, typename V, typename W, detail::SupportedCoefficient T>
	[[nodiscard]] constexpr auto
	induced_vjp(const linalg::LinearMap<V, W, T>& a,
	            const linalg::LinearMap<exterior::PowerSpace<W, K>, exterior::PowerSpace<V, K>, T>& seed) noexcept
	{
		linalg::LinearMap<W, V, T> out;
		linalg::LinearMap<V, W, T> axis;
		for (std::size_t i = 0; i < space_traits<V>::dimension; ++i)
			for (std::size_t j = 0; j < space_traits<W>::dimension; ++j)
			{
				axis(j, i) = 1;
				const auto d = induced_jvp<K>(a, axis);
				for (std::size_t p = 0; p < exterior::PowerSpace<V, K>::size; ++p)
					for (std::size_t q = 0; q < exterior::PowerSpace<W, K>::size; ++q)
						out(i, j) += seed(p, q) * d(q, p);
				axis(j, i) = 0;
			}
		return out;
	}
} // namespace almond::math::calculus
