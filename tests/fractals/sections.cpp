#include "../cases/tesseract.hpp"
#include "almond/math/geometry/cell_section.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_sections() -> bool
	{
		using namespace geometry;
		Tesseract<double> cube;
		std::array<FacetVertices, 8> facets{};
		for (unsigned i = 0; i < 16; ++i)
			for (unsigned j = 0; j < 4; ++j)
				facets[2 * j + ((i >> j) & 1)].push_back(i);
		auto cut = [&](double w, bool solid, std::span<const FacetVertices> f)
		{
			return cell_section(*cube.slice(w), cube.vertices, cube.edges, f, solid);
		};
		for (double w : {0., 1.})
			for (bool body : {false, true})
			{
				auto c = cut(w, body, facets);
				if (!c || c->hits.count != 8 || c->edges.size() != 12 || c->faces.size() != 6 || c->solid != body ||
				    c->hits.coplanar_count != size_t(w * 12) || c->coplanar_facets.size() != size_t(w))
					return false;
				for (auto& face : c->faces)
					if (face.cycle.size() != 4)
						return false;
			}
		auto empty = cut(2, true, facets);
		return empty && !empty->hits.count && !empty->solid && empty->faces.empty() && !cut(0, true, {}) &&
		       !cut(0, false, std::span(facets).first(7));
	}
} // namespace almond::math::tests
