#pragma once
#include "almond/math/lie/exp.hpp"
namespace almond::math::lie
{
	namespace series
	{
		/// Integral of exp(t (omega+sigma I)) for 0 <= t <= 1, including singular generators.
		template <typename V, typename T>
		[[nodiscard]] auto phi_one(const linalg::LinearMap<V, V, T>& omega, T sigma) noexcept
			-> std::expected<linalg::LinearMap<V, V, T>, NumericError>
		{
			constexpr auto n = space_traits<V>::dimension;
			const auto id = linalg::identity<V, T>();
			if (!std::isfinite(sigma) || !detail::finite(omega))
				return std::unexpected(NumericError::non_finite);
			if (norm_one(omega) == 0)
			{
				const T scale = sigma == 0 ? T{1} : std::expm1(sigma) / sigma;
				if (!std::isfinite(scale))
					return std::unexpected(NumericError::out_of_range);
				return id * scale;
			}
			auto z = omega + id * sigma;
			if (norm_one(z) < T{0.25})
			{
				auto result = id, term = id;
				for (unsigned i = 1; i <= 32; ++i)
				{
					term = linalg::compose(z, term) / static_cast<T>(i + 1);
					result += term;
					if (norm_one(term) < std::numeric_limits<T>::epsilon())
						return result;
				}
				return std::unexpected(NumericError::no_convergence);
			}
			linalg::Mat<2 * n, 2 * n, T> block;
			for (std::size_t i = 0; i < n; ++i)
			{
				block(i, n + i) = 1;
				for (std::size_t j = 0; j < n; ++j)
					block(i, j) = z(i, j);
			}
			const auto e = exponential(block);
			if (!e)
				return std::unexpected(e.error());
			linalg::LinearMap<V, V, T> result;
			for (std::size_t i = 0; i < n; ++i)
				for (std::size_t j = 0; j < n; ++j)
					result(i, j) = (*e)(i, n + j);
			return result;
		}
	} // namespace series
	template <std::size_t N, typename T, typename A>
	[[nodiscard]] auto exp(const Tangent<Similarity<N>, T, A>& x) noexcept -> std::expected<Sim<N, T, A>, NumericError>
	{
		using V = VectorSpace<N, A>;
		const auto m = hat(x);
		const auto sigma = x[x.size - 1];
		const auto s = std::exp(sigma);
		if (!detail::finite(m))
			return std::unexpected(NumericError::non_finite);
		if (!(s > 0) || !std::isfinite(s))
			return std::unexpected(NumericError::out_of_range);
		linalg::LinearMap<V, V, T> omega;
		Element<V, T> v;
		for (std::size_t i = 0; i < N; ++i)
		{
			v.at({i}) = m(i, N);
			for (std::size_t j = 0; j < N; ++j)
				if (i != j)
					omega(i, j) = m(i, j);
		}
		auto phi = series::phi_one(omega, sigma);
		if (!phi)
			return std::unexpected(phi.error());
		auto rotation = series::exponential(omega);
		if (!rotation)
			return std::unexpected(rotation.error());
		return from_affine<Similarity<N>>(
			geometry::Affine<T, A, A, N>{*rotation * s, geometry::Displacement<T, A, N>{linalg::apply(*phi, v)}});
	}
	template <std::size_t N, typename T, typename A>
	[[nodiscard]] auto log(const Sim<N, T, A>& g) noexcept -> std::expected<Tangent<Similarity<N>, T, A>, NumericError>
	{
		const auto s = scale_factor(g);
		const auto sigma = std::log(s);
		auto r = g.linear() / s;
		auto omega = series::logarithm(r);
		if constexpr (N >= 2 && N <= 4)
		{
			auto rotation = SO<N, T, A>::from_matrix(r);
			if (!rotation)
				return std::unexpected(rotation.error());
			auto tangent = lie::log(*rotation);
			if (!tangent)
				return std::unexpected(tangent.error());
			omega = hat(*tangent);
		}
		if (!omega)
			return std::unexpected(omega.error());
		auto phi = series::phi_one(*omega, sigma);
		if (!phi)
			return std::unexpected(phi.error());
		auto f = linalg::qr(*phi);
		if (!f)
			return std::unexpected(f.error());
		auto v = linalg::least_squares(*f, g.translation());
		if (!v)
			return std::unexpected(v.error());
		typename Sim<N, T, A>::Matrix m;
		for (std::size_t i = 0; i < N; ++i)
		{
			for (std::size_t j = 0; j < N; ++j)
				m(i, j) = (*omega)(i, j);
			m(i, i) += sigma;
			m(i, N) = v->at({i});
		}
		auto x = vee<Similarity<N>>(m);
		if (!x)
			return std::unexpected(x.error());
		auto check = lie::exp(*x);
		if (!check ||
		    series::norm_one(check->matrix() - g.matrix()) > group_detail::tolerance<T> * series::norm_one(g.matrix()))
			return std::unexpected(NumericError::no_convergence);
		return x;
	}
} // namespace almond::math::lie
