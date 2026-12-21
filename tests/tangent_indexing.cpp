#include "almond/math/geometry/tangent_indices.hpp"
#include "cases/mikk_reference.hpp"
#include "tangent_cases.hpp"

namespace almond::math::tests
{
	auto tangent_indexing() -> bool
	{
		using namespace geometry;
		mikk::Square square;
		const auto original = square.ids;
		std::array<FullTangent<>, 6> frames{};
		for (int mode = 0; mode < 3; ++mode)
		{
			if (mode == 1)
				square.uv[5] = square.uv[1];
			if (mode == 2)
			{
				square = mikk::Square{};
				for (std::size_t i = 3; i < 6; ++i)
					square.uv[i][0] += 2;
			}
			const auto input = *square.prepare();
			if (mode == 1)
			{
				std::array<FullTangent<>, 6> by_corner{};
				if (!generate_tangents(input, std::span{by_corner}))
					return false;
				const auto map = split_tangent_vertices(input, by_corner);
				if (!map)
					return false;
				const auto source = map->vertex_to_corner[map->corner_to_vertex[3]];
				if (source != 3 || by_corner[source].compact.sign != -1)
					return false;
			}
			if (!generate_tangents(input, std::span{frames}) ||
			    split_tangent_vertices(input, std::span{frames}.first<5>()))
				return false;
			const auto split = split_tangent_vertices(input, frames);
			if (!split || split->vertex_to_corner.size() != (mode == 0 ? 4u : 6u) ||
			    split->corner_to_vertex.size() != 6 || original != square.ids)
				return false;
			for (std::size_t i = 0; i < 6; ++i)
			{
				const auto j = split->vertex_to_corner.at(split->corner_to_vertex.at(i));
				const auto& a = input.corners()[i];
				const auto& b = input.corners()[j];
				const auto& f = frames[i];
				const auto& g = frames[j];
				if (a.vertex != b.vertex || a.position != b.position || a.normal != b.normal || a.uv != b.uv ||
				    f.compact.sign != g.compact.sign || f.scale_s != g.scale_s || f.scale_t != g.scale_t ||
				    f.source != g.source)
					return false;
				for (std::size_t k = 0; k < 3; ++k)
					if (f.compact.tangent.coordinates()[k] != g.compact.tangent.coordinates()[k] ||
					    f.bitangent.coordinates()[k] != g.bitangent.coordinates()[k])
						return false;
			}
			frames[4].scale_s = std::numeric_limits<float>::quiet_NaN();
			if (split_tangent_vertices(input, frames))
				return false;
		}
		return true;
	}
} // namespace almond::math::tests
