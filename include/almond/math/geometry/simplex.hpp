#pragma once
#include <optional>

#include "almond/math/geometry/affine_frame.hpp"
namespace almond::math::geometry
{
	template <std::size_t K, typename T = float, typename F = void, std::size_t N = 3>
	requires(K <= N)
	class Simplex
	{
	public:
		using Frame = AffineFrame<T, F, N>;
		using Position = Point<T, F, N>;
		using Vertices = std::array<Position, K + 1>;
		using Weights = std::array<T, K + 1>;
		struct Projection
		{
			Weights barycentric{};
			Position projected;
			Displacement<T, F, N> residual;
			T distance{};
			bool in_hull{}, contained{};
		};
		[[nodiscard]] static auto make(const Vertices& vertices, linalg::RankTolerance<T> tol = {}) noexcept
			-> std::expected<Simplex, NumericError>
		{
			using Directions = Subspace<VectorSpace<N, F>, T, K>;
			typename Directions::Basis edges{};
			for (std::size_t i = 0; i < K; ++i)
				edges.at(i) = (vertices.at(i + 1) - vertices.front()).coordinates();
			auto directions = Directions::make(edges, tol);
			if (!directions)
			{
				if (directions.error() != NumericError::degenerate)
					return std::unexpected(directions.error());
				const auto hull = affine_hull(vertices, tol);
				if (!hull)
					return std::unexpected(hull.error());
				return Simplex{vertices, hull->dimension(), {}, 0, tol};
			}
			auto frame = Frame::make(vertices.front(), *directions, tol);
			if (!frame)
				return std::unexpected(frame.error());
			auto measure = frame->projector().parallelotope_measure();
			for (std::size_t i = 2; i <= K; ++i)
				measure /= static_cast<T>(i);
			if (!std::isfinite(measure) || measure == 0)
				return std::unexpected(NumericError::out_of_range);
			return Simplex{vertices, K, *frame, measure, tol};
		}
		using Differentials = std::array<linalg::Covector<VectorSpace<N, F>, T>, K + 1>;
		/// Apply the existing QR to ambient unit displacements without translating the origin.
		[[nodiscard]] auto differentials() const noexcept -> std::expected<Differentials, NumericError>
		{
			if (!frame_)
				return std::unexpected(NumericError::degenerate);
			Differentials gradients{};
			for (std::size_t j = 0; j < N; ++j)
			{
				linalg::Vec<T, N, F> e;
				e[j] = 1;
				auto q = frame_->projector().evaluate(e);
				if (!q)
					return std::unexpected(q.error());
				for (std::size_t i = 1; i <= K; ++i)
				{
					gradients[i][j] = q->coordinates[i - 1];
					gradients[0][j] -= gradients[i][j];
				}
				if (!std::isfinite(gradients[0][j]))
					return std::unexpected(NumericError::out_of_range);
			}
			return gradients;
		}
		[[nodiscard]] auto rank() const noexcept
		{
			return rank_;
		}
		[[nodiscard]] auto measure() const noexcept
		{
			return measure_;
		}
		[[nodiscard]] auto reconstruct(const Weights& weights) const noexcept
		{
			return affine_combination(vertices_, weights);
		}
		[[nodiscard]] auto project(Position x) const noexcept -> std::expected<Projection, NumericError>
		{
			if (!frame_)
				return std::unexpected(NumericError::degenerate);
			const auto result = frame_->project(x);
			if (!result)
				return std::unexpected(result.error());
			Projection out;
			out.distance = result->distance;
			out.projected = frame_->origin() + Displacement<T, F, N>{result->projected};
			out.residual = Displacement<T, F, N>{result->residual};
			out.in_hull = result->contained;
			out.barycentric.front() = 1;
			for (std::size_t i = 0; i < K; ++i)
			{
				out.barycentric.at(i + 1) = result->coordinates.at(i);
				out.barycentric.front() -= result->coordinates.at(i);
			}
			if (!std::isfinite(out.barycentric.front()) || !detail::finite(out.projected.coordinates()))
				return std::unexpected(NumericError::out_of_range);
			out.contained = out.in_hull && std::ranges::all_of(out.barycentric,
			                                                   [this](T w)
			                                                   {
																   return w >= -tol_.relative;
															   });
			return out;
		}
		[[nodiscard]] auto barycentric(Position x) const noexcept -> std::expected<Weights, NumericError>
		{
			const auto projected = project(x);
			if (!projected)
				return std::unexpected(projected.error());
			if (!projected->in_hull)
				return std::unexpected(NumericError::out_of_range);
			return projected->barycentric;
		}

	private:
		Simplex(Vertices vertices, std::size_t rank, std::optional<Frame> frame, T measure,
		        linalg::RankTolerance<T> tol) noexcept
			: vertices_(vertices), rank_(rank), frame_(frame), measure_(measure), tol_(tol)
		{}
		Vertices vertices_;
		std::size_t rank_;
		std::optional<Frame> frame_;
		T measure_;
		linalg::RankTolerance<T> tol_;
	};
} // namespace almond::math::geometry
