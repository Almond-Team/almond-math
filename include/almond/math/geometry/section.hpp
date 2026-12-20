#pragma once
#include "almond/math/geometry/affine_frame.hpp"
namespace almond::math::geometry
{
	struct EdgeIndices
	{
		std::size_t first, second;
	};
	enum class SectionSource
	{
		vertex,
		edge
	};
	template <typename T, typename F, std::size_t N>
	struct ProjectedPoint
	{
		std::size_t id{};
		typename Projector<VectorSpace<N, F>, T>::Components coordinates{};
		Displacement<T, F, N> residual;
		T distance{};
		bool contained{};
	};
	template <typename T, typename F, std::size_t N, std::size_t M>
	[[nodiscard]] auto project_vertices(const AffineFrame<T, F, N>& frame,
	                                    const std::array<Point<T, F, N>, M>& vertices) noexcept
		-> std::expected<std::array<ProjectedPoint<T, F, N>, M>, NumericError>
	{
		std::array<ProjectedPoint<T, F, N>, M> result{};
		for (std::size_t i = 0; i < M; ++i)
		{
			const auto p = frame.project(vertices.at(i));
			if (!p)
				return std::unexpected(p.error());
			result.at(i) = {i, p->coordinates, Displacement<T, F, N>{p->residual}, p->distance, p->contained};
		}
		return result;
	}
	template <typename T, std::size_t N, std::size_t M, std::size_t E>
	struct Section
	{
		struct Hit
		{
			SectionSource source;
			std::size_t id;
			T parameter;
			std::array<T, N> coordinates;
		};
		std::array<Hit, M + E> vertices{};
		std::array<std::size_t, E> coplanar_edges{};
		std::size_t count{}, coplanar_count{};
	};
	/// Edge and vertex IDs index the input arrays. Every on-plane vertex occurs at most once.
	template <typename T, typename F, std::size_t N, std::size_t M, std::size_t E>
	[[nodiscard]] auto section(const AffineFrame<T, F, N>& frame, const std::array<Point<T, F, N>, M>& points,
	                           const std::array<EdgeIndices, E>& edges,
	                           T tolerance = 32 * std::numeric_limits<T>::epsilon()) noexcept
		-> std::expected<Section<T, N, M, E>, NumericError>
	{
		if (frame.dimension() != N - 1 || tolerance < 0 || !std::isfinite(tolerance))
			return std::unexpected(NumericError::invalid_argument);
		auto normals = frame.projector().orthogonal_complement();
		if (!normals)
			return std::unexpected(normals.error());
		const auto normal = normals->basis().front();
		const auto projections = project_vertices(frame, points);
		if (!projections)
			return std::unexpected(projections.error());
		Section<T, N, M, E> result;
		std::array<T, M> heights{};
		for (std::size_t i = 0; i < M; ++i)
		{
			auto& f = heights.at(i);
			f = linalg::dot(normal, (points.at(i) - frame.origin()).coordinates());
			if (!std::isfinite(f))
				return std::unexpected(NumericError::out_of_range);
			if (std::abs(f) <= tolerance)
			{
				f = 0;
				result.vertices.at(result.count++) = {SectionSource::vertex, i, 0, projections->at(i).coordinates};
			}
		}
		for (std::size_t j = 0; j < E; ++j)
		{
			auto [u, v] = edges.at(j);
			if (u >= M || v >= M)
				return std::unexpected(NumericError::out_of_range);
			auto a = heights.at(u), b = heights.at(v);
			if (a == 0 && b == 0)
				result.coplanar_edges.at(result.coplanar_count++) = j;
			if (a == 0 || b == 0 || (a > 0) == (b > 0))
				continue;
			const T scale = std::max(std::abs(a), std::abs(b));
			const auto t = (a / scale) / ((a / scale) - (b / scale));
			auto& hit = result.vertices.at(result.count++);
			hit = {SectionSource::edge, j, t, {}};
			for (std::size_t k = 0; k < N - 1; ++k)
				hit.coordinates.at(k) =
					std::lerp(projections->at(u).coordinates.at(k), projections->at(v).coordinates.at(k), t);
		}
		return result;
	}
} // namespace almond::math::geometry
