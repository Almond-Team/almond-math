#pragma once
#include "almond/math/geometry/projection.hpp"
#include "almond/math/linalg/spectral.hpp"

namespace almond::math::geometry
{
	namespace subspace_ops
	{
		template <typename V, typename T, std::size_t A, std::size_t B>
		auto joined(const Subspace<V, T, A>& a, const Subspace<V, T, B>& b) noexcept
		{
			constexpr auto n = space_traits<V>::dimension;
			linalg::LinearMap<VectorSpace<2 * n>, V, T> map;
			for (std::size_t j = 0; j < a.dimension(); ++j)
				linalg::set_column(map, j, a.basis()[j]);
			for (std::size_t j = 0; j < b.dimension(); ++j)
				linalg::set_column(map, n + j, -b.basis()[j]);
			return map;
		}
	} // namespace subspace_ops
	template <typename V, typename T, std::size_t A, std::size_t B>
	[[nodiscard]] auto sum(const Subspace<V, T, A>& a, const Subspace<V, T, B>& b,
	                       linalg::RankTolerance<T> tol = {}) noexcept
	{
		return image(subspace_ops::joined(a, b), tol);
	}
	template <typename V, typename T, std::size_t A, std::size_t B>
	[[nodiscard]] auto direct_sum(const Subspace<V, T, A>& a, const Subspace<V, T, B>& b,
	                              linalg::RankTolerance<T> tol = {}) noexcept
		-> std::expected<Subspace<V, T>, NumericError>
	{
		auto result = sum(a, b, tol);
		if (result && result->dimension() != a.dimension() + b.dimension())
			return std::unexpected(NumericError::degenerate);
		return result;
	}
	template <typename V, typename T, std::size_t A, std::size_t B>
	[[nodiscard]] auto intersection(const Subspace<V, T, A>& a, const Subspace<V, T, B>& b,
	                                linalg::RankTolerance<T> tol = {}) noexcept
		-> std::expected<Subspace<V, T>, NumericError>
	{
		const auto joined = subspace_ops::joined(a, b);
		const auto null = kernel(joined, tol);
		if (!null)
			return std::unexpected(null.error());
		// (x,y) in ker[U,-V] gives the common vector Ux. Unused columns map to zero.
		auto left = joined;
		for (std::size_t j = space_traits<V>::dimension; j < 2 * space_traits<V>::dimension; ++j)
			linalg::set_column(left, j, Element<V, T>{});
		decltype(left) vectors;
		for (std::size_t j = 0; j < null->dimension(); ++j)
			linalg::set_column(vectors, j, linalg::apply(left, null->basis()[j]));
		return image(vectors, tol);
	}
	template <typename V, typename T>
	struct PrincipalAngles
	{
		std::array<T, space_traits<V>::dimension> radians{};
		std::size_t count{};
	};
	template <typename V, typename T, std::size_t A, std::size_t B>
	[[nodiscard]] auto principal_angles(linalg::SpectralProvider<T> provider, const Subspace<V, T, A>& a,
	                                    const Subspace<V, T, B>& b,
	                                    const linalg::LinearMap<V, V, T>& gram = linalg::identity<V, T>()) noexcept
		-> std::expected<PrincipalAngles<V, T>, NumericError>
	{
		const auto u = Projector<V, T>::make(a, gram);
		if (!u)
			return std::unexpected(u.error());
		const auto v = Projector<V, T>::make(b, gram);
		if (!v)
			return std::unexpected(v.error());
		auto f = linalg::svd(provider, linalg::compose(linalg::transpose(u->whitened_basis()), v->whitened_basis()));
		if (!f)
			return std::unexpected(f.error());
		PrincipalAngles<V, T> result;
		result.count = std::min(a.dimension(), b.dimension());
		for (std::size_t j = 0; j < result.count; ++j)
			result.radians.at(j) = std::acos(std::clamp(f->values.at(j), T{}, T{1}));
		return result;
	}
} // namespace almond::math::geometry
