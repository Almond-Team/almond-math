#pragma once

#include <vector>

#include "almond/math/geometry/section.hpp"

namespace almond::math::geometry
{
	enum class Chart
	{
		orthographic,
		perspective,
		stereographic
	};

	/// The last selected axis is not implicitly a depth coordinate. Depth is named independently.
	template <class T, std::size_t N, std::size_t K, class From = void, class To = void>
	requires(K > 0 && K <= N)
	struct PointProjection
	{
		std::array<std::size_t, K> axes;
		Chart kind = Chart::orthographic;
		std::size_t depth = N - 1;
		T scale = 1;
		[[nodiscard]] auto operator()(Point<T, From, N> point) const -> std::expected<Point<T, To, K>, NumericError>
		{
			const auto& x = point.coordinates();
			if (!detail::finite(x))
				return std::unexpected(NumericError::non_finite);
			std::array<bool, N> used{};
			for (auto axis : axes)
			{
				if (axis >= N || used[axis])
					return std::unexpected(NumericError::invalid_argument);
				used[axis] = true;
			}
			T factor = 1;
			if (kind != Chart::orthographic)
			{
				if (depth >= N || used[depth] || !(scale > 0) || !std::isfinite(scale))
					return std::unexpected(NumericError::invalid_argument);
				if (kind == Chart::stereographic &&
				    (K + 1 != N ||
				     std::abs(linalg::length(x) - scale) > scale * T{32} * std::numeric_limits<T>::epsilon()))
					return std::unexpected(NumericError::out_of_range);
				const T divisor = kind == Chart::perspective ? x[depth] : scale - x[depth];
				if (divisor == 0)
					return std::unexpected(kind == Chart::perspective ? NumericError::zero_divisor :
					                                                    NumericError::at_infinity);
				factor = scale / divisor;
			}
			linalg::Vec<T, K, To> y{};
			for (std::size_t i = 0; i < K; ++i)
				y[i] = x[axes[i]] * factor;
			if (!detail::finite(y))
				return std::unexpected(NumericError::out_of_range);
			return Point<T, To, K>{y};
		}
	};

	template <class Point>
	struct Vertex
	{
		std::size_t id;
		Point point;
	};

	template <class X, class Map>
	[[nodiscard]] auto cascade(Vertex<X> v, const Map& map)
	{
		const auto result = map(v.point);
		using Out = Vertex<typename decltype(result)::value_type>;
		using Return = std::expected<Out, NumericError>;
		if (!result)
			return Return{std::unexpected(result.error())};
		return Return{Out{v.id, *result}};
	}

	template <class X, class Map, class Next, class... More>
	[[nodiscard]] auto cascade(Vertex<X> v, const Map& map, const Next& next, const More&... rest)
	{
		auto first = cascade(v, map);
		return first.and_then(
			[&](auto x)
			{
				return cascade(x, next, rest...);
			});
	}

	template <typename T, std::size_t N, class F = void>
	struct Halfspace
	{
		linalg::Vec<T, N, F> outward;
		T offset; // dot(outward, point) <= offset
	};

	template <class P>
	struct Diagram
	{
		std::vector<Vertex<P>> vertices;
		std::vector<EdgeIndices> edges;
	};

	/// The eye must see exactly the selected facet. Edge endpoints index the vertex array.
	/// Dropping the largest normal component gives a nonsingular chart on the facet.
	template <class T, std::size_t N, class From = void, class To = void>
	requires(N >= 2)
	[[nodiscard]] auto schlegel(std::span<const Vertex<Point<T, From, N>>> vertices, std::span<const EdgeIndices> edges,
	                            std::span<const Halfspace<T, N, From>> facets, std::size_t selected,
	                            Point<T, From, N> eye, T tolerance = T{32} * std::numeric_limits<T>::epsilon())
		-> std::expected<Diagram<Point<T, To, N - 1>>, NumericError>
	{
		if (selected >= facets.size() || vertices.empty() || !detail::finite(eye.coordinates()) || tolerance < 0 ||
		    !std::isfinite(tolerance))
			return std::unexpected(NumericError::invalid_argument);
		for (auto edge : edges)
			if (edge.first >= vertices.size() || edge.second >= vertices.size() || edge.first == edge.second)
				return std::unexpected(NumericError::invalid_argument);
		for (std::size_t i = 0; i < facets.size(); ++i)
		{
			const auto& face = facets[i];
			const auto distance = linalg::dot(face.outward, eye.coordinates()) - face.offset;
			if (!std::isfinite(distance) || !(linalg::length(face.outward) > 0) ||
			    (i == selected ? distance <= tolerance : distance >= -tolerance))
				return std::unexpected(NumericError::degenerate);
		}
		const auto& face = facets[selected];
		std::size_t drop = 0;
		for (std::size_t j = 1; j < N; ++j)
			if (std::abs(face.outward[j]) > std::abs(face.outward[drop]))
				drop = j;
		const T height = linalg::dot(face.outward, eye.coordinates()) - face.offset;
		Diagram<Point<T, To, N - 1>> result;
		result.edges.assign(edges.begin(), edges.end());
		result.vertices.reserve(vertices.size());
		for (const auto& v : vertices)
		{
			const auto& x = v.point.coordinates();
			if (!detail::finite(x))
				return std::unexpected(NumericError::non_finite);
			for (const auto& f : facets)
				if (linalg::dot(f.outward, x) - f.offset > tolerance)
					return std::unexpected(NumericError::out_of_range);
			const T den = height + (face.offset - linalg::dot(face.outward, x));
			if (!(den > 0) || !std::isfinite(den))
				return std::unexpected(NumericError::degenerate);
			const auto projected = eye.coordinates() + (x - eye.coordinates()) * (height / den);
			if (!detail::finite(projected))
				return std::unexpected(NumericError::out_of_range);
			linalg::Vec<T, N - 1, To> value{};
			for (std::size_t j = 0; j < N; ++j)
				if (j != drop)
					value[j - (j > drop)] = projected[j];
			result.vertices.push_back({v.id, Point<T, To, N - 1>{value}});
		}
		return result;
	}
} // namespace almond::math::geometry
