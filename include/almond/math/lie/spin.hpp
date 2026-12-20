#pragma once
#include "almond/math/lie/algebra.hpp"
namespace almond::math::lie
{
	template <std::size_t N, typename T, typename F>
	[[nodiscard]] constexpr auto bivector(const Tangent<Cover<N>, T, F>& x) noexcept
	{
		using V = VectorSpace<N, F>;
		auto m = hat(x);
		exterior::KVector<V, 2, T> b;
		for (std::size_t j = 1, k = 0; j < N; ++j)
			for (std::size_t i = 0; i < j; ++i)
				b.at({k++}) = -m(j, i) / 2;
		return b;
	}
	template <std::size_t N, typename T, typename F>
	[[nodiscard]] auto spin_generator(const exterior::KVector<VectorSpace<N, F>, 2, T>& b) noexcept
	{
		typename Spin<N, T, F>::Matrix m;
		for (std::size_t j = 1, k = 0; j < N; ++j)
			for (std::size_t i = 0; i < j; ++i)
			{
				m(i, j) = 2 * b.at({k++});
				m(j, i) = -m(i, j);
			}
		return vee<Cover<N>>(m);
	}
	template <typename T, typename F>
	[[nodiscard]] constexpr auto differential(const Tangent<Cover<2>, T, F>& x) noexcept -> numbers::Complex<T>
	{
		return {0, x[0] / 2};
	}
	template <typename T, typename F>
	[[nodiscard]] constexpr auto differential(const Tangent<Cover<3>, T, F>& x) noexcept
	{
		return spin::complex_matrix<spin::Module::pauli, F, F>(linalg::Quat<T>{0, x[0] / 2, x[1] / 2, x[2] / 2});
	}
	template <typename T, typename F>
	[[nodiscard]] constexpr auto differential(const Tangent<Cover<4>, T, F>& x) noexcept
		-> std::pair<linalg::Quat<T>, linalg::Quat<T>>
	{
		return {{0, x[0], x[1], x[2]}, {0, x[3], x[4], x[5]}};
	}
} // namespace almond::math::lie
