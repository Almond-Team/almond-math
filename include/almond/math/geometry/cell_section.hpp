#pragma once

#include <map>
#include <set>
#include <vector>

#include "almond/math/geometry/section.hpp"

namespace almond::math::geometry
{
	using FacetVertices = std::vector<size_t>;
	struct CutFace
	{
		size_t source_facet;
		std::vector<size_t> cycle;
	};
	template <class Hits>
	struct CellSection
	{
		Hits hits;
		std::vector<EdgeIndices> edges;
		std::vector<CutFace> faces;
		std::vector<size_t> coplanar_facets;
		bool solid{};
	};
	/// Input indices are the IDs of one convex 4-cell. Order each face outwards in frame coordinates.
	template <class T, class F, size_t M, size_t E>
	[[nodiscard]] auto cell_section(const AffineFrame<T, F, 4>& frame, const std::array<Point<T, F, 4>, M>& points,
	                                const std::array<EdgeIndices, E>& edges, std::span<const FacetVertices> facets,
	                                bool filled, T tol = 32 * std::numeric_limits<T>::epsilon())
		-> std::expected<CellSection<Section<T, 4, M, E>>, NumericError>
	{
		if (facets.empty())
			return std::unexpected(NumericError::unavailable);
		auto hits = section(frame, points, edges, tol);
		if (!hits)
			return std::unexpected(hits.error());
		CellSection<Section<T, 4, M, E>> result{*hits};
		using V = linalg::Vec3<T>;
		auto pos = [&](size_t i)
		{
			const auto& c = hits->vertices[i].coordinates;
			return linalg::make_vec(c[0], c[1], c[2]);
		};
		V center{};
		for (size_t i = 0; i < hits->count; ++i)
			center = center + pos(i);
		if (hits->count)
			center = scale(center, T(1) / T(hits->count));
		std::array<unsigned, E> incidence{};
		std::map<std::pair<size_t, size_t>, int> uses;
		std::set<FacetVertices> seen;
		bool volume = false;
		for (size_t f = 0; f < facets.size(); ++f)
		{
			std::array<bool, M> members{};
			if (facets[f].size() < 4)
				return std::unexpected(NumericError::invalid_argument);
			for (auto v : facets[f])
			{
				if (v >= M || members[v])
					return std::unexpected(NumericError::invalid_argument);
				members[v] = true;
			}
			auto belongs = [&](size_t j)
			{
				return members[edges[j].first] && members[edges[j].second];
			};
			for (size_t j = 0; j < E; ++j)
				incidence[j] += belongs(j);
			FacetVertices ids;
			size_t on = 0;
			for (size_t i = 0; i < hits->count; ++i)
			{
				auto& hit = hits->vertices[i];
				bool vertex = hit.source == SectionSource::vertex;
				if (vertex ? members[hit.id] : belongs(hit.id))
				{
					ids.push_back(i);
					on += vertex;
				}
			}
			if (on == facets[f].size())
			{
				result.coplanar_facets.push_back(f);
				continue;
			}
			if (ids.size() < 2 || !seen.insert(ids).second)
				continue;
			if (ids.size() == 2)
			{
				uses.try_emplace({ids[0], ids[1]}, 0);
				continue;
			}
			V mid{};
			for (auto id : ids)
				mid = mid + pos(id);
			mid = scale(mid, T(1) / T(ids.size()));
			auto u = pos(ids.front()) - mid;
			V n{};
			for (size_t j = 1; j < ids.size(); ++j)
			{
				auto test = linalg::cross(u, pos(ids[j]) - mid);
				if (linalg::dot(test, test) > linalg::dot(n, n))
					n = test;
			}
			auto len = linalg::length(n);
			if (!(len > 0))
				return std::unexpected(NumericError::degenerate);
			n = scale(n, T(1) / len);
			auto d = linalg::dot(n, mid - center);
			volume |= std::abs(d) > tol;
			if (d < 0)
				n = scale(n, T(-1));
			auto v = linalg::cross(n, u);
			auto angle = [&](size_t i)
			{
				auto p = pos(i) - mid;
				return std::atan2(linalg::dot(p, v), linalg::dot(p, u));
			};
			std::ranges::sort(ids, {}, angle);
			for (size_t j = 0; j < ids.size(); ++j)
			{
				auto a = ids[j], b = ids[(j + 1) % ids.size()];
				uses[std::minmax(a, b)] += a < b ? 1 : -1;
			}
			result.faces.push_back({f, std::move(ids)});
		}
		for (auto n : incidence)
			if (n < 3)
				return std::unexpected(NumericError::unavailable);
		for (auto [e, w] : uses)
		{
			if (volume && w)
				return std::unexpected(NumericError::unavailable);
			result.edges.push_back({e.first, e.second});
		}
		result.solid = filled && volume;
		return result;
	}
} // namespace almond::math::geometry
