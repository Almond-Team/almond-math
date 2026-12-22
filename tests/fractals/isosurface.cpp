#include <set>

#include "almond/math/fractals/isosurface.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	auto fractal_isosurface() -> bool
	{
		using namespace fractals;
		using P = geometry::Point<double>;
		auto box = [](double y)
		{
			return geometry::Aabb<double>::make(P{linalg::make_vec(0., y, 0.)}, P{linalg::make_vec(1., y + 1, 1.)})
			    .value();
		};
		const IsoField plane = [](auto x) -> FieldValue<double>
		{
			return Distance<double>{x[0] - .25, Guarantee::signed_distance};
		};
		const auto left = extract(box(0), plane, {3}).value(), right = extract(box(1), plane, {3}).value();
		auto edge = [](const IsoSurface& s)
		{
			std::set<double> seam;
			for (auto p : s.points)
				if (p[1] == 1)
					seam.insert(p[2]);
			return seam;
		};
		if (edge(left) != edge(right) || edge(left).size() != 9 || !left.pruned || left.unresolved ||
		    left.samples >= 729)
			return false;
		for (auto s : {&left, &right})
		{
			if (s->faces.size() != 128 || s->points.size() != 81 || s->pruned + s->resolved != 512)
				return false;
			for (auto p : s->points)
				if (std::abs(p[0] - .25) > 1e-12)
					return false;
			for (auto [i, j, k] : s->faces)
				if (linalg::cross(s->points[j] - s->points[i], s->points[k] - s->points[i])[0] <= 0)
					return false;
		}
		const auto mid = extract(box(0), plane, {2, .087}).value();
		if (mid.faces.empty())
			return false;
		for (auto p : mid.points)
			if (std::abs(p[0] - .337) > 1e-12)
				return false;
		for (auto options : {IsoOptions{3, 0, 1000, 1000, 1000, 1}, IsoOptions{3, 0, 9}, IsoOptions{3, 0, 100, 3},
		                     IsoOptions{3, 0, 1000, 1000, 0}})
		{
			auto s = extract(box(1), plane, options).value();
			if (!s.unresolved || s.pruned + s.resolved + s.unresolved != 512 || s.samples > options.probes ||
			    s.visited > options.nodes || s.faces.size() > options.triangles)
				return false;
		}
		return !extract(box(0), plane, {21});
	}
} // namespace almond::math::tests
