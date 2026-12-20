#pragma once
#include "almond/math/geometry/projection.hpp"
#include "almond/math/geometry/roles.hpp"
namespace almond::math::geometry
{
	template <typename T, typename F = void, std::size_t N = 3>
	class AffineFrame
	{
	public:
		using V = VectorSpace<N, F>;
		using Position = Point<T, F, N>;
		using Projection = Projector<V, T>;
		using Components = typename Projection::Components;
		template <std::size_t K>
		[[nodiscard]] static auto make(Position origin, const Subspace<V, T, K>& directions,
		                               linalg::RankTolerance<T> tol = {}) noexcept
			-> std::expected<AffineFrame, NumericError>
		{
			if (!detail::finite(origin.coordinates()))
				return std::unexpected(NumericError::non_finite);
			auto p = Projection::make(directions, linalg::identity<V, T>(), tol);
			if (!p)
				return std::unexpected(p.error());
			return AffineFrame{origin, *p};
		}
		[[nodiscard]] auto origin() const noexcept
		{
			return origin_;
		}
		[[nodiscard]] auto dimension() const noexcept
		{
			return projection_.dimension();
		}
		[[nodiscard]] auto projector() const noexcept -> const Projection&
		{
			return projection_;
		}
		[[nodiscard]] auto coordinates(Position x) const noexcept
		{
			return projection_.coordinates((x - origin_).coordinates());
		}
		[[nodiscard]] auto project(Position x) const noexcept
		{
			return projection_.evaluate((x - origin_).coordinates());
		}
		[[nodiscard]] auto reconstruct(const Components& c) const noexcept
		{
			return origin_ + Displacement<T, F, N>{projection_.reconstruct(c)};
		}

	private:
		AffineFrame(Position origin, Projection p) noexcept : origin_(origin), projection_(p) {}
		Position origin_;
		Projection projection_;
	};

	template <typename T, typename F, std::size_t N, std::size_t M>
	requires(M > 0)
	[[nodiscard]] auto affine_hull(const std::array<Point<T, F, N>, M>& points,
	                               linalg::RankTolerance<T> tol = {}) noexcept
		-> std::expected<AffineFrame<T, F, N>, NumericError>
	{
		using V = VectorSpace<N, F>;
		linalg::LinearMap<VectorSpace<(M > 1 ? M - 1 : 1)>, V, T> edges;
		for (std::size_t i = 1; i < M; ++i)
			linalg::set_column(edges, i - 1, (points.at(i) - points.front()).coordinates());
		auto basis = image(edges, tol);
		if (!basis)
			return std::unexpected(basis.error());
		return AffineFrame<T, F, N>::make(points.front(), *basis);
	}
	template <typename T, typename F, std::size_t N, std::size_t M>
	requires(M > 0)
	[[nodiscard]] auto affinely_independent(const std::array<Point<T, F, N>, M>& points,
	                                        linalg::RankTolerance<T> tol = {}) noexcept
		-> std::expected<bool, NumericError>
	{
		auto hull = affine_hull(points, tol);
		if (!hull)
			return std::unexpected(hull.error());
		return hull->dimension() == M - 1;
	}
	enum class WeightRule
	{
		affine,
		convex
	};
	template <typename T, typename F, std::size_t N, std::size_t M>
	requires(M > 0)
	[[nodiscard]] auto affine_combination(const std::array<Point<T, F, N>, M>& points, const std::array<T, M>& weights,
	                                      WeightRule rule = WeightRule::affine,
	                                      T tolerance = 32 * std::numeric_limits<T>::epsilon()) noexcept
		-> std::expected<Point<T, F, N>, NumericError>
	{
		if (!std::isfinite(tolerance) || tolerance < 0)
			return std::unexpected(NumericError::invalid_argument);
		T sum{};
		auto value = points.front().coordinates();
		for (std::size_t i = 0; i < M; ++i)
		{
			auto w = weights.at(i);
			if (!std::isfinite(w) || !detail::finite(points.at(i).coordinates()))
				return std::unexpected(NumericError::non_finite);
			if (rule == WeightRule::convex && w < 0)
				return std::unexpected(NumericError::invalid_argument);
			sum += w;
			if (i)
				value = value + (points.at(i) - points.front()).coordinates() * w;
		}
		if (!std::isfinite(sum) || std::abs(sum - 1) > tolerance)
			return std::unexpected(NumericError::invalid_argument);
		if (!detail::finite(value))
			return std::unexpected(NumericError::out_of_range);
		return Point<T, F, N>{value};
	}
} // namespace almond::math::geometry
