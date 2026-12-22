#include "almond/math/geometry/point_projection.hpp"
#include "cases.hpp"

namespace almond::math::tests
{
	auto fractal_projection() -> bool
	{
		using namespace geometry;
		using P = Point<double>;
		using Project = PointProjection<double, 3, 2>;
		Project camera{{0, 1}, Chart::perspective};
		Project sphere{{0, 1}, Chart::stereographic};
		if (camera(P{}).error() != NumericError::zero_divisor ||
		    sphere(P{linalg::make_vec(0., 0., 1.)}).error() != NumericError::at_infinity ||
		    sphere(P{linalg::make_vec(1., 0., 0.)})->coordinates()[0] != 1 || sphere(P{}) || Project{{0, 0}}(P{}))
			return false;
		linalg::Vec<double, 8> p{};
		p[7] = 6;
		p[0] = 4;
		p[4] = 2;
		p[2] = 2;
		const auto chain = cascade(Vertex{37, Point<double, void, 8>{p}}, PointProjection<double, 8, 4>{{7, 0, 4, 2}},
		                           PointProjection<double, 4, 3>{{0, 1, 2}, Chart::perspective}, camera);
		if (!chain || chain->id != 37 || chain->point.coordinates()[0] != 3 || chain->point.coordinates()[1] != 2)
			return false;
		std::array<Vertex<P>, 8> cube{};
		std::array<Halfspace<double, 3>, 6> planes{};
		std::array<EdgeIndices, 12> edges{};
		std::size_t next = 0;
		for (unsigned i = 0; i < 8; ++i)
		{
			cube[i] = {55 + i, P{linalg::make_vec(i & 1 ? 1. : -1., i & 2 ? 1. : -1., i & 4 ? 1. : -1.)}};
			for (auto bit : {1u, 2u, 4u})
				if (!(i & bit))
					edges[next++] = {i, i | bit};
		}
		for (unsigned i = 0; i < 6; ++i)
		{
			planes[i].outward[i / 2] = i % 2 ? 1. : -1.;
			planes[i].offset = 1;
		}
		const auto out = schlegel<double, 3, void>(cube, edges, planes, 5, P{linalg::make_vec(0., 0., 2.)});
		if (!out || out->vertices.size() != 8 || out->edges.size() != 12 ||
		    schlegel<double, 3, void>(cube, edges, planes, 5, P{}))
			return false;
		for (std::size_t i = 0; i < 8; ++i)
			if (out->vertices[i].id != 55 + i ||
			    std::abs(std::abs(out->vertices[i].point.coordinates()[0]) - (i < 4 ? 1. / 3 : 1.)) > 1e-12)
				return false;
		for (std::size_t i = 0; i < 12; ++i)
			if (out->edges[i].first != edges[i].first || out->edges[i].second != edges[i].second)
				return false;
		return true;
	}
} // namespace almond::math::tests
