#include "almond/math/coordinates/generalized.hpp"
#include "cases/surfaces.hpp"
#include "runtime_cases.hpp"
#ifdef ALMOND_MATH_TEST_CGAL
#include <CGAL/Barycentric_coordinates_2/Discrete_harmonic_coordinates_2.h>
#include <CGAL/Barycentric_coordinates_2/Mean_value_coordinates_2.h>
#include <CGAL/Barycentric_coordinates_2/Wachspress_coordinates_2.h>
#include <CGAL/Simple_cartesian.h>
#endif
namespace almond::math::tests
{
	bool cage_weights()
	{
		using namespace coordinates;
		using M = PolygonMethod;
		using V = linalg::Vec2<double>;
		auto p = [](double x, double y)
		{
			return linalg::make_vec(x, y);
		};
		std::array vertices{p(0, 0), p(1, 0), p(1.25, .75), p(.5, 1.5), p(-.25, .75)};
		std::array ids{8uz, 3uz, 7uz, 1uz, 5uz};
		for (auto m : {M::wachspress, M::mean_value, M::discrete_harmonic})
		{
			auto eval = [&](V x)
			{
				return polygon_weights<double, void>(vertices, x, m, ids).value();
			};
			auto w = eval(p(.5, .5));
			if (w.ids[2] != 7 || eval(vertices[2]).values[2] != 1 || eval(p(.25, 0)).values[0] != .75)
				return false;
			std::array reference =
				m == M::wachspress ? std::array{.25, .25, 1. / 6, 1. / 6, 1. / 6} :
				m == M::mean_value ? std::array{.24330308108742452, .24330308108742452, .1800605044918176,
				                                .1532728288415157, .1800605044918176} :
									 std::array{7. / 30, 7. / 30, .2, 2. / 15, .2};
			for (std::size_t i = 0; i < 5; ++i)
				if (std::abs(reference[i] - w.values[i]) > 1e-12)
					return false;
#ifdef ALMOND_MATH_TEST_CGAL
			using P = CGAL::Simple_cartesian<double>::Point_2;
			std::vector<P> poly;
			for (auto& a : vertices)
				poly.emplace_back(a[0], a[1]);
			std::vector<double> out;
			using namespace CGAL::Barycentric_coordinates;
			if (m == M::wachspress)
				wachspress_coordinates_2(poly, P(.5, .5), std::back_inserter(out));
			else if (m == M::mean_value)
				mean_value_coordinates_2(poly, P(.5, .5), std::back_inserter(out));
			else
				discrete_harmonic_coordinates_2(poly, P(.5, .5), std::back_inserter(out));
			for (std::size_t i = 0; i < 5; ++i)
				if (std::abs(out[i] - w.values[i]) > 1e-12)
					return false;
#endif
		}
		vertices[3] = p(.5, .4);
		auto q = p(.6, .25);
		auto w = polygon_weights<double, void>(vertices, q).value();
		if (linalg::length(w.interpolate(
							   [&](auto i)
							   {
								   return vertices[i];
							   }) -
		                   q) > 1e-10 ||
		    polygon_weights<double, void>(vertices, q, M::wachspress) ||
		    polygon_weights<double, void>(vertices, q, M::discrete_harmonic))
			return false;
		using X = linalg::Vec3<double>;
		for (auto s : {cases::tetrahedron(), cases::sphere()})
		{
			std::vector<X> points;
			for (auto [x, y, z] : s.points)
				points.push_back(linalg::make_vec(x, y, z));
			auto v = linalg::make_vec(.1, .2, .3);
			auto weight = mean_value_3d<double, void>(points, s.faces, v).value();
			if (linalg::length(weight.interpolate(
								   [&](auto i)
								   {
									   return points[i];
								   }) -
			                   v) > 1e-10)
				return false;
			auto [i, j, k] = s.faces[0];
			auto face =
				mean_value_3d<double, void>(points, s.faces, (points[i] + points[j] + points[k]) * (1. / 3)).value();
			if (std::abs(face.values[i] - 1. / 3) > 1e-10)
				return false;
			auto ordered = mean_value_3d<double, void>(points, s.faces, points[i]).value();
			if (std::abs(ordered.values[i] - 1) > 1e-12)
				return false;
			s.faces.pop_back();
			if (mean_value_3d<double, void>(points, s.faces, v))
				return false;
		}
		return true;
	}
} // namespace almond::math::tests
