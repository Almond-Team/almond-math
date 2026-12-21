#include <cmath>
#include <cstdio>
#include <numbers>

#ifdef ALMOND_MATH_TEST_GLM
#include <glm/ext/matrix_clip_space.hpp>
#include <glm/mat4x4.hpp>
#endif
#ifdef ALMOND_MATH_TEST_CGLM
#include <cglm/clipspace/persp_rh_zo.h>
#endif
#ifdef ALMOND_MATH_TEST_IMATH
#include <ImathBox.h>
#endif
#ifdef ALMOND_MATH_TEST_MATHGEOLIB
#include <Geometry/AABB.h>
#include <Geometry/Ray.h>
using MathGeoBox = MATH_NS::AABB;
using MathGeoRay = MATH_NS::Ray;
using MathGeoVector = MATH_NS::float3;
#endif
#ifdef ALMOND_MATH_TEST_CGAL
#include <CGAL/Exact_predicates_exact_constructions_kernel.h>
#include <CGAL/Intersections_3/Ray_3_Triangle_3.h>
#endif

#include "almond/math/graphics.hpp"
#include "runtime_cases.hpp"

namespace
{
	namespace math = almond::math;
	namespace g = math::geometry;
	namespace la = math::linalg;

	template <g::ClipConvention Convention>
	auto camera(g::ScreenY vertical) -> bool
	{
		using Frame = g::frame::View;
		using Screen = g::ScreenFrame<Convention, Frame>;
		constexpr double near_z = 0.1;
		constexpr double far_z = 10.0;
		const auto view = g::Viewport<double>{25.0, 50.0, 640.0, 480.0, vertical};
		const auto perspective = g::perspective_intrinsics<Convention>(
			g::CameraIntrinsics<double>{523, 510, 252, 300, 640, 480, vertical, g::PixelCenters::integer}, near_z,
			far_z);
		const auto ortho = g::orthographic<Convention>(g::Frustum<double>{-2, 2, -2, 2, near_z, far_z});
		if (!perspective || !ortho)
		{
			return false;
		}
		constexpr auto sign = Convention.handedness == g::Handedness::right ? -1.0 : 1.0;
		constexpr auto near_depth = Convention.order == g::DepthOrder::reverse ? 1.0 : 0.0;
		const auto optical_axis = g::project(
			*perspective, g::Point<double, Frame>{la::make_vec<double, Frame>(0.0, 0.0, sign * near_z)}, view);
		const auto far = g::project(*perspective,
		                            g::Point<double, Frame>{la::make_vec<double, Frame>(0.0, 0.0, sign * far_z)}, view);
		const auto pixel = la::make_vec<double, Screen>(380.5, 400.5);
		const auto next = la::make_vec<double, Screen>(420.5, 200.5);
		const auto ray = g::screen_ray(*perspective, pixel, view);
		const auto second_ray = g::screen_ray(*perspective, next, view);
		const auto orthographic_ray = g::screen_ray(*ortho, pixel, view);
		const auto second_orthographic = g::screen_ray(*ortho, next, view);
		if (!optical_axis || !far || !ray || !second_ray || !orthographic_ray || !second_orthographic)
		{
			return false;
		}
		const auto sample = ray->at(2.0);
		const auto orthographic_sample = orthographic_ray->at(2.0);
		if (!sample || !orthographic_sample)
		{
			return false;
		}
		const auto screen = g::project(*perspective, *sample, view);
		const auto ortho_screen = g::project(*ortho, *orthographic_sample, view);
		constexpr auto tolerance = 1e-10;
		return std::abs(optical_axis->coordinates().at({0}) - 277.5) < tolerance &&
		       std::abs(optical_axis->coordinates().at({1}) - 350.5) < tolerance &&
		       std::abs(optical_axis->coordinates().at({2}) - near_depth) < tolerance &&
		       std::abs(far->coordinates().at({2}) - (1.0 - near_depth)) < tolerance &&
		       la::length(ray->origin().coordinates()) == 0.0 &&
		       la::distance(ray->axis().direction().coordinates(), second_ray->axis().direction().coordinates()) >
		           0.1 &&
		       la::distance(orthographic_ray->origin().coordinates(), second_orthographic->origin().coordinates()) >
		           0.1 &&
		       la::distance(orthographic_ray->axis().direction().coordinates(),
		                    second_orthographic->axis().direction().coordinates()) == 0.0 &&
		       screen && ortho_screen && std::abs(screen->coordinates().at({0}) - pixel.at({0})) < tolerance &&
		       std::abs(screen->coordinates().at({1}) - pixel.at({1})) < tolerance &&
		       std::abs(ortho_screen->coordinates().at({0}) - pixel.at({0})) < tolerance &&
		       std::abs(ortho_screen->coordinates().at({1}) - pixel.at({1})) < tolerance;
	}

	auto perspective_reference() -> bool
	{
		constexpr g::ClipConvention convention{g::Handedness::right, g::DepthRange::zero_to_one,
		                                       g::DepthOrder::forward};
		constexpr auto fov = std::numbers::pi_v<float> / 3.0F;
		const auto projection = g::perspective_fov<convention>(fov, 1.5F, 0.1F, 100.0F);
		if (!projection || g::perspective_fov<convention>(fov, 0.0F, 0.1F, 100.0F))
		{
			return false;
		}
		constexpr auto tolerance = 2e-6F;
		const auto& m = projection->matrix;
#ifdef ALMOND_MATH_TEST_GLM
		const auto glm_matrix = glm::perspectiveRH_ZO(fov, 1.5F, 0.1F, 100.0F);
		if (std::abs(m(0, 0) - glm_matrix[0][0]) > tolerance || std::abs(m(2, 3) - glm_matrix[3][2]) > tolerance)
		{
			return false;
		}
#endif
#ifdef ALMOND_MATH_TEST_CGLM
		mat4 cglm_matrix{};
		glm_perspective_rh_zo(fov, 1.5F, 0.1F, 100.0F, cglm_matrix);
		if (std::abs(m(1, 1) - cglm_matrix[1][1]) > tolerance || std::abs(m(2, 3) - cglm_matrix[3][2]) > tolerance)
		{
			return false;
		}
#endif
		return std::abs(m(1, 1) - 1.0F / std::tan(fov * 0.5F)) < tolerance;
	}
	auto pivot_and_path() -> bool
	{
		using Point = g::Point<double>;
		const Point pivot{la::make_vec(2.0, 3.0, 0.0)};
		const Point offset{la::make_vec(3.0, 3.0, 0.0)};
		const auto rotation =
			la::UnitQuat<double>::from_axis_angle(la::make_vec(0.0, 0.0, 1.0), std::numbers::pi / 2.0);
		if (!rotation)
		{
			return false;
		}
		const auto rigid = g::rigid_about(pivot, *rotation);
		if (!rigid)
		{
			return false;
		}
		const auto first = g::catmull_rom(pivot, pivot, offset, offset, 0.0);
		const auto last = g::catmull_rom(pivot, pivot, offset, offset, 1.0);
		const auto mid =
			g::catmull_rom(Point{la::make_vec(1.0, 3.0, 0.0)}, pivot, offset, Point{la::make_vec(4.0, 3.0, 0.0)}, 0.5);
		double previous = 20.0;
		for (int i = 0; i <= 16; ++i)
		{
			const auto value = g::monotone_cubic(19.0, 20.0, 50.0, 201.0, static_cast<double>(i) / 16.0);
			if (!value || *value < previous || *value > 50.0)
			{
				return false;
			}
			previous = *value;
		}
		const auto fixed = g::transform_point(*rigid, pivot);
		const auto rotated = g::transform_point(*rigid, offset);
		return rigid && first && last && mid && previous == 50.0 &&
		       la::distance(fixed.coordinates(), pivot.coordinates()) < 1e-14 &&
		       la::distance(rotated.coordinates(), la::make_vec(2.0, 4.0, 0.0)) < 1e-14 &&
		       la::distance(first->coordinates(), pivot.coordinates()) == 0.0 &&
		       la::distance(last->coordinates(), offset.coordinates()) == 0.0 && mid->coordinates().at({0}) == 2.5;
	}
	auto bounds_and_ray() -> bool
	{
		using Point = g::Point<double>;
		const auto point = [](double x, double y, double z)
		{
			return Point{la::make_vec(x, y, z)};
		};
		const auto axis = g::UnitDirection<double>::make(g::Direction<double>{la::make_vec(1.0, 0.0, 0.0)});
		const auto box = g::Aabb<double>::make(point(-1, -2, -3), point(1, 2, 3));
		const auto point_box = g::Aabb<double>::make(point(1, 1, 1), point(1, 1, 1));
		if (!axis || !box || !point_box)
		{
			return false;
		}
		const auto inside = g::intersect(*g::Ray<double>::make(point(0, 0, 0), *axis), *box);
		const auto grazing = g::intersect(*g::Ray<double>::make(point(-2, 2, 0), *axis), *box);
		const auto outside = g::intersect(*g::Ray<double>::make(point(-2, 3, 0), *axis), *box);
		auto map = g::Affine<double, void, void>{la::identity<math::VectorSpace<3>, double>(), {}};
		map.linear(0, 0) = -2.0;
		map.linear(0, 1) = 0.75;
		const auto image = g::transform_bounds(map, *box);
		if (!inside || !*inside || !grazing || !*grazing || !outside || *outside || !image)
		{
			return false;
		}
		for (const auto x : {-1.0, 1.0})
		{
			for (const auto y : {-2.0, 2.0})
			{
				for (const auto z : {-3.0, 3.0})
				{
					if (!g::contains(*image, g::transform_point(map, point(x, y, z))))
					{
						return false;
					}
				}
			}
		}
#ifdef ALMOND_MATH_TEST_IMATH
		const Imath::Box3d reference{Imath::V3d(-1, -2, -3), Imath::V3d(1, 2, 3)};
		for (const auto y : {0.0, 2.0, 3.0})
		{
			if (reference.intersects(Imath::V3d(0, y, 0)) != g::contains(*box, point(0, y, 0)))
			{
				return false;
			}
		}
#endif
#ifdef ALMOND_MATH_TEST_MATHGEOLIB
		const MathGeoBox mathgeo_box(MathGeoVector(-1, -2, -3), MathGeoVector(1, 2, 3));
		float near_distance{};
		float far_distance{};
		const auto reference_ray = MathGeoRay(MathGeoVector(0, 0, 0), MathGeoVector(1, 0, 0));
		if (!mathgeo_box.Intersects(reference_ray, near_distance, far_distance) ||
		    std::abs(near_distance - (*inside)->begin) > 1e-6 || std::abs(far_distance - (*inside)->end) > 1e-6)
		{
			return false;
		}
#endif
		return (*inside)->begin == 0.0 && (*inside)->end == 1.0 && (*grazing)->begin == 1.0 && (*grazing)->end == 3.0 &&
		       !point_box->empty() && g::contains(*point_box, point(1, 1, 1)) &&
		       unite(g::Aabb<double>{}, *box).minimum().coordinates().at({0}) == -1.0;
	}
	auto segment_and_plane() -> bool
	{
		using Point = g::Point<double>;
		const auto at = [](double x, double y, double z)
		{
			return Point{la::make_vec(x, y, z)};
		};
		const auto axis = [](double x, double y, double z)
		{
			return *g::UnitDirection<double>::make(g::Direction<double>{la::make_vec(x, y, z)});
		};
		const auto point = la::make_vec(3.0, 4.0);
		const auto end = la::make_vec(2.0, 0.0);
		const auto collapsed = g::closest_point(point, end, end);
		const auto segment = g::closest_point(point, la::make_vec(0.0, 0.0), end);
		const auto up = axis(0.0, 0.0, 1.0);
		const auto horizontal = axis(1.0, 0.0, 0.0);
		const auto plane = *g::Plane<double>::make(g::Normal<double>{la::make_vec(0.0, 0.0, 1.0)}, -2.0);
		const auto scaled = *g::Plane<double>::make(g::Normal<double>{la::make_vec(0.0, 0.0, -2.0)}, 4.0);
		const auto line = *g::Line<double>::make(at(0, 0, 4), up);
		const auto intersection = g::intersect(line, plane);
		const auto other = g::intersect(line, scaled);
		const auto behind = g::intersect(*g::Ray<double>::make(line.origin(), up), plane);
		const auto disjoint = g::intersect(*g::Line<double>::make(at(0, 0, 0), horizontal), plane);
		const auto coplanar = g::intersect(*g::Line<double>::make(at(0, 0, 2), horizontal), plane);
		return collapsed && segment && collapsed->parameter == 0.0 && collapsed->distance_squared == 17.0 &&
		       segment->parameter == 1.0 && segment->distance_squared == 17.0 && intersection && intersection->hit &&
		       intersection->hit->distance == -2.0 && other && other->hit &&
		       other->hit->distance == intersection->hit->distance && behind &&
		       behind->relation == g::PlaneRelation::behind_ray && disjoint &&
		       disjoint->relation == g::PlaneRelation::parallel && coplanar &&
		       coplanar->relation == g::PlaneRelation::coplanar;
	}
	auto triangle_queries() -> bool
	{
		using Point = g::Point<double>;
		const auto at = [](double x, double y, double z)
		{
			return Point{la::make_vec(x, y, z)};
		};
		const auto axis = [](double x, double y, double z)
		{
			return *g::UnitDirection<double>::make(g::Direction<double>{la::make_vec(x, y, z)});
		};
		const auto ray = *g::Ray<double>::make(at(0.5, 0.5, 2), axis(0.0, 0.0, -1.0));
		const auto inside = *g::Ray<double>::make(at(0.125, 0.25, 2), axis(0.0, 0.0, -1.0));
		const auto coplanar = *g::Ray<double>::make(at(0.25, 0.25, 0), axis(1.0, 0.0, 0.0));
		const auto a = *g::Triangle<double>::make(at(0, 0, 0), at(1, 0, 0), at(0, 1, 0));
		const auto b = *g::Triangle<double>::make(at(1, 1, 0), at(0, 1, 0), at(1, 0, 0));
		const auto back = *g::Triangle<double>::make(at(0, 0, 0), at(0, 1, 0), at(1, 0, 0));
		const auto hit = g::intersect(inside, a);
		const auto shared_a = g::intersect(ray, a);
		const auto shared_b = g::intersect(ray, b);
		const auto opened = g::intersect(ray, a, g::FaceCull::none, g::TriangleBoundary::open);
		const auto excluded = g::intersect(ray, back, g::FaceCull::back);
		const auto flat = g::intersect(coplanar, a);
		// The numerator for the third weight is exactly one after cancellation.
		constexpr double m = 0x1p27;
		const auto sloped = g::Triangle<double>::make(at(0, 0, 0), at(m, m - 1, 0), at(0, -m, 0));
		const auto close = g::Ray<double>::make(at(m - 1, m - 2, 2), axis(0, 0, -1));
		const auto winding = g::orientation(la::make_vec(0., 0.), la::make_vec(m, m - 1), la::make_vec(m + 1, m));
		if (!sloped || !close || winding != g::Orientation::positive)
			return false;
		const auto edge = g::intersect(*close, *sloped, g::FaceCull::none, g::TriangleBoundary::open);
		const auto same_point = [](const Point& p, const Point& q)
		{
			for (std::size_t i = 0; i < 3; ++i)
				if (p.coordinates()[i] != q.coordinates()[i])
					return false;
			return true;
		};
		if (!edge || !edge->hit || !same_point(edge->hit->point, at(m - 1, m - 2, 0)) ||
		    edge->hit->barycentric[2] != 0x1p-54)
			return false;
		// Neither area nor volume fits binary64. Their quotient still does.
		constexpr double s = 0x1p-600;
		const auto tiny = g::Triangle<double>::make(at(0, 0, 0), at(s, 0, 0), at(0, s, 0));
		const auto probe = g::Ray<double>::make(at(s / 4, s / 2, s), axis(0, 0, -1));
		if (!tiny || !probe ||
		    g::orientation(at(0, 0, 0), at(s, 0, 0), at(0, s, 0), at(0, 0, s)) != g::Orientation::positive)
			return false;
		const auto scaled = g::intersect(*probe, *tiny);
		if (!scaled || !scaled->hit || scaled->hit->distance != s ||
		    !same_point(scaled->hit->point, at(s / 4, s / 2, 0)) ||
		    scaled->hit->barycentric != std::array{.25, .25, .5})
			return false;
		constexpr double n = 1073741824.0;
		const auto difficult =
			g::orientation(la::make_vec(0.0, 0.0), la::make_vec(n, n + 1.0), la::make_vec(n + 1.0, n + 2.0));
		constexpr auto maximum = std::numeric_limits<double>::max();
		const auto extreme = g::orientation(at(-maximum, 0, 0), at(maximum, 0, 0), at(0, 1, 0), at(0, 0, 1));
#ifdef ALMOND_MATH_TEST_CGAL
		using Kernel = CGAL::Exact_predicates_exact_constructions_kernel;
		const auto sign =
			CGAL::orientation(Kernel::Point_2(0, 0), Kernel::Point_2(n, n + 1.0), Kernel::Point_2(n + 1.0, n + 2.0));
		const Kernel::Triangle_3 tri{Kernel::Point_3(0, 0, 0), Kernel::Point_3(1, 0, 0), Kernel::Point_3(0, 1, 0)};
		const Kernel::Ray_3 line{Kernel::Point_3(0.125, 0.25, 2), Kernel::Vector_3(0, 0, -1)};
		if (!difficult || static_cast<int>(*difficult) != static_cast<int>(sign) ||
		    (hit && hit->hit.has_value()) != CGAL::do_intersect(line, tri))
		{
			return false;
		}
#endif
		return hit && hit->hit && hit->hit->distance == 2.0 &&
		       hit->hit->barycentric == std::array{0.625, 0.125, 0.25} && shared_a && shared_a->hit && shared_b &&
		       shared_b->hit && opened && !opened->hit && excluded && !excluded->hit && flat &&
		       flat->relation == g::TriangleRelation::coplanar && difficult == g::Orientation::negative &&
		       extreme == g::Orientation::positive;
	}
	auto mesh_picking() -> bool
	{
		constexpr g::ClipConvention convention{g::Handedness::right, g::DepthRange::zero_to_one,
		                                       g::DepthOrder::reverse};
		using Frame = g::frame::View;
		using Screen = g::ScreenFrame<convention, Frame>;
		using Point = g::Point<double, Frame>;
		const auto at = [](double x, double y, double z)
		{
			return Point{la::make_vec<double, Frame>(x, y, z)};
		};
		const std::array vertices{
			at(-0.5, -0.5, -8), at(2, -0.5, -8), at(-0.5, 2, -8), at(-0.5, -0.5, -4), at(2, -0.5, -4), at(-0.5, 2, -4),
		};
		const std::array<std::uint32_t, 6> indices{0, 1, 2, 3, 4, 5};
		const auto view = [&](std::span<const Point> points)
		{
			const auto span = math::StridedSpan<const Point>::make(points, points.size());
			return g::MeshView<double, Frame>::make(g::PointSetView<const double, Frame>::from_aos(*span),
			                                        std::span{indices});
		};
		const auto projection = g::perspective_fov<convention>(std::numbers::pi / 3.0, 1.5, 0.1, 100.0);
		if (!projection)
		{
			return false;
		}
		const auto pixel = la::make_vec<double, Screen>(320.0, 240.0);
		const g::Viewport<double> viewport{0.0, 0.0, 640.0, 480.0, g::ScreenY::down};
		const auto ray = g::screen_ray(*projection, pixel, viewport);
		const auto mesh = view(vertices);
		if (!ray || !mesh)
		{
			return false;
		}
		auto map = g::Affine<double, Frame, Frame>{la::identity<math::VectorSpace<3, Frame>, double>(), {}};
		map.linear(2, 2) = 2.0;
		const auto local = g::closest_hit(*ray, map, *mesh);
		const std::array<std::size_t, 2> reverse{1, 0};
		const auto reversed = g::closest_hit(*ray, map, *mesh, g::FaceCull::none, g::TriangleBoundary::closed, reverse);
		auto world_vertices = vertices;
		for (auto& vertex : world_vertices)
		{
			auto coordinates = vertex.coordinates();
			coordinates.at({2}) *= 0.5;
			vertex = Point{coordinates};
		}
		const auto world = view(world_vertices);
		const auto original = g::closest_hit(*ray, *world);
		map.linear(2, 2) = 0.0;
		const auto collapsed = g::transform_ray(map, *ray);
		if (!local || !*local || !reversed || !*reversed || !original || !*original)
		{
			return false;
		}
		const auto picked = g::project(*projection, (*local)->intersection.point, viewport);
		return (*local)->face == 1 && (*reversed)->face == 1 && (*local)->intersection.distance == 2.0 &&
		       (*original)->intersection.distance == (*local)->intersection.distance &&
		       (*reversed)->intersection.distance == (*local)->intersection.distance && !collapsed &&
		       collapsed.error() == math::NumericError::degenerate && picked &&
		       picked->coordinates().at({0}) == pixel.at({0}) && picked->coordinates().at({1}) == pixel.at({1});
	}
} // namespace

auto almond::math::tests::cpu_graphics() -> bool
{
	using enum g::Handedness;
	using enum g::DepthRange;
	using enum g::DepthOrder;
	if (!camera<g::ClipConvention{right, zero_to_one, forward}>(g::ScreenY::up) ||
	    !camera<g::ClipConvention{right, negative_one_to_one, reverse}>(g::ScreenY::down) ||
	    !camera<g::ClipConvention{left, zero_to_one, reverse}>(g::ScreenY::up) ||
	    !camera<g::ClipConvention{left, negative_one_to_one, forward}>(g::ScreenY::down) || !perspective_reference())
	{
		std::fputs("Camera coverage failed.\n", stderr);
		return false;
	}
	if (!pivot_and_path())
	{
		std::fputs("Pivot and camera path failed.\n", stderr);
		return false;
	}
	if (!bounds_and_ray())
	{
		std::fputs("AABB and ray interval failed.\n", stderr);
		return false;
	}
	if (!segment_and_plane())
	{
		std::fputs("Segment and plane queries failed.\n", stderr);
		return false;
	}
	if (!triangle_queries())
	{
		std::fputs("Robust triangle queries failed.\n", stderr);
		return false;
	}
	if (!mesh_picking())
	{
		std::fputs("Closest mesh picking failed.\n", stderr);
		return false;
	}
	return true;
}
