#pragma once

#include <algorithm>
#include <tuple>

#include "almond/math/geometry/tangents.hpp"

namespace almond::math::geometry
{
	/// A gather map for every channel plus an index per original triangle corner.
	struct TangentIndices
	{
		std::pmr::vector<std::size_t> vertex_to_corner, corner_to_vertex;
	};

	template <class Frame>
	[[nodiscard]] auto split_tangent_vertices(const TangentInput<Frame>& input,
	                                          std::type_identity_t<std::span<const FullTangent<Frame>>> frames,
	                                          std::pmr::memory_resource& memory = *std::pmr::get_default_resource())
		-> std::expected<TangentIndices, TangentError>
	{
		const auto corners = input.corners();
		if (corners.size() != frames.size())
			return std::unexpected(TangentError::invalid_count);
		using Map = std::pmr::vector<std::size_t>;
		TangentIndices result{Map{&memory}, Map{&memory}};
		result.corner_to_vertex.resize(corners.size());
		result.vertex_to_corner.reserve(corners.size());
		// Sort only corner IDs, reusing the gather buffer as temporary storage.
		const auto key = [&](std::size_t i)
		{
			const auto& a = corners[i];
			const auto& f = frames[i];
			const auto& t = f.compact.tangent.coordinates();
			const auto& b = f.bitangent.coordinates();
			return std::tie(a.vertex, a.uv, a.normal, f.compact.sign, t[0], t[1], t[2], b[0], b[1], b[2], f.scale_s,
			                f.scale_t, f.source, f.collapsed_position, f.collapsed_uv);
		};
		auto less = [&](std::size_t a, std::size_t b)
		{
			const auto order = key(a) <=> key(b);
			return order == 0 ? a < b : order < 0;
		};
		for (std::size_t i = 0; i < frames.size(); ++i)
		{
			const auto& f = frames[i];
			if (f.source == TangentSource::undefined || std::abs(f.compact.sign) != 1 || !std::isfinite(f.scale_s) ||
			    !std::isfinite(f.scale_t))
				return std::unexpected(TangentError::invalid_frame);
			for (std::size_t j = 0; j < 3; ++j)
				if (!std::isfinite(f.compact.tangent.coordinates()[j]) || !std::isfinite(f.bitangent.coordinates()[j]))
					return std::unexpected(TangentError::invalid_frame);
			result.vertex_to_corner.push_back(i);
		}
		std::ranges::sort(result.vertex_to_corner, less);
		std::size_t representative = 0;
		for (const auto i : result.vertex_to_corner)
		{
			if (key(representative) != key(i))
				representative = i;
			result.corner_to_vertex[i] = representative;
		}
		result.vertex_to_corner.clear();
		// Each representative is the first corner in its group, hence already assigned.
		for (std::size_t i = 0; i < corners.size(); ++i)
		{
			auto& index = result.corner_to_vertex[i];
			if (index == i)
			{
				index = result.vertex_to_corner.size();
				result.vertex_to_corner.push_back(i);
			}
			else
				index = result.corner_to_vertex[index];
		}
		return result;
	}
} // namespace almond::math::geometry
