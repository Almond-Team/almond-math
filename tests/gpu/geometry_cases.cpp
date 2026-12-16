#include "almond/math/geometry/spatial_queries.hpp"
#include "almond/math/geometry/triangle_query.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	void geometry_cases(Suite& s)
	{
		namespace g = almond::math::geometry;
		namespace l = almond::math::linalg;
		using Point = g::Point<float>;
		using Dir = g::Direction<float>;
		const auto x = l::make_vec(1.f, 0.f, 0.f), y = l::make_vec(0.f, 1.f, 0.f), z = l::make_vec(0.f, 0.f, 1.f);
		const auto one = x + y + z;
		g::Affine<> m;
		m.linear(0, 0) = -2;
		m.linear(1, 1) = m.linear(2, 2) = 1;
		auto shear = m;
		shear.linear(0, 1) = 1;
		shear.translation = g::Displacement<>{l::make_vec(3.f, 2.f, 1.f)};
		g::Normal<> n{z};
		require(!g::tangent_frame(m, n, Dir{z}, 1) && !g::tangent_frame(m, g::Normal<>{}, Dir{x}, 1) &&
		        !g::tangent_frame(m, n, Dir{x}, 0));
		const auto box = *g::Aabb<>::make(Point{-one}, Point{one});
		const auto image = *g::transform_bounds(shear, box);
		for (unsigned k = 0; k < 8; ++k)
		{
			auto v = l::make_vec(k & 1 ? 1.f : -1.f, k & 2 ? 1.f : -1.f, k & 4 ? 1.f : -1.f);
			require(g::contains(image, g::transform_point(shear, Point{v})));
		}
		const auto plane = *g::Plane<>::make(g::Normal<>{z * 2.f}, -2);
		const Point p{z * 3.f};
		require(g::signed_distance(p, plane) == 2 && g::distance_squared(p, plane) == 4 &&
		        g::closest_point(p, plane)->coordinates()[2] == 1);
		require(!g::closest_point(p, g::Aabb<>{}) && g::distance(Point{}, box) == 0);
		const auto v = l::make_vec(1.f, 1.f);
		auto screen = g::closest_point(l::make_vec(2.f, 3.f), v, v);
		require(screen && screen->parameter == 0 && screen->distance_squared == 5);
		auto ray = *g::Ray<>::make(Point{l::make_vec(.25f, .25f, 1.f)}, *g::UnitDirection<float, void>::make(Dir{-z}));
		auto triangle = *g::Triangle<>::make(Point{}, Point{x}, Point{y});
		auto hit = g::intersect(ray, triangle);
		require(hit && hit->hit && hit->hit->distance == 1);
		auto slab = *g::Ray<>::make(Point{y}, *g::UnitDirection<float, void>::make(Dir{x}));
		auto interval = g::intersect(slab, box);
		require(interval && *interval && (*interval)->begin == 0 && (*interval)->end == 1);
		const float e = 0x1p-23f;
		auto candidate = *g::Triangle<>::make(Point{}, Point{l::make_vec(1.f, 1.f + e, 0.f)}, Point{y});
		auto nearRay = *g::Ray<>::make(Point{l::make_vec(1 - e, 1.f, 1.f)}, ray.axis());
		auto refined = g::intersect(nearRay, candidate);
		require(refined && refined->hit && refined->hit->distance / 2 < hit->hit->distance,
		        "refine original candidate 3");
		constexpr g::ClipConvention clip{g::Handedness::right, g::DepthRange::negative_one_to_one,
		                                 g::DepthOrder::reverse};
		auto projection = g::perspective<clip, void>(g::Frustum<float>{-1, 1, -1, 1, 1, 8});
		const auto planes = g::extract_planes<clip>(projection->matrix);
		require(planes && g::classify(*planes, Point{-2.f * z}) == g::Visibility::inside &&
		        g::classify(*planes, Point{-.5f * z}, .5f) == g::Visibility::boundary &&
		        g::classify(*planes, box) == g::Visibility::boundary);
		const std::array<float, 4> signs{1, -1, -1, 1};
		for (auto kind : {"source", "ir"})
		{
			auto out = s.run({s.root / "precise-column" / kind / "geometry.spv"},
			                 std::bit_cast<std::array<unsigned, 4>>(signs), 320, 4);
			for (unsigned i = 0; i < 4; ++i)
			{
				auto w = [&](unsigned j)
				{
					return out.at(i * 80 + j);
				};
				auto check = [&](unsigned j, double cpu, double ref)
				{
					s.check({"geometry", "reflection+pick"}, i * 80 + j, cpu, std::bit_cast<float>(w(j)), ref);
				};
				auto frame = g::tangent_frame(m, n, Dir{x + y}, signs[i]);
				require(frame && std::abs(l::dot(frame->tangent, frame->bitangent)) < 1e-6);
				const double a = 1 / std::sqrt(5.);
				check(0, frame->tangent[0], -2 * a);
				check(1, frame->tangent[1], a);
				check(3, frame->bitangent[0], signs[i] * a);
				check(4, frame->bitangent[1], signs[i] * 2 * a);
				check(6, frame->sign, -signs[i]);
				require(w(7) == 0 && w(8) == 4 && w(9) == 2);
				require(w(10) == 2 && w(11) == 0 && w(12) == 1 && w(13) == 1);
				check(14, 1, 1);
				check(15, 8, 8);
				for (unsigned k = 0; k < 3; ++k)
				{
					check(16 + k, image.minimum().coordinates()[k], k == 1 ? 1 : 0);
					check(19 + k, image.maximum().coordinates()[k], k == 0 ? 6 : k == 1 ? 3 : 2);
				}
				check(22, 2, 2);
				check(23, 4, 4);
				check(24, 1, 1);
				check(25, 0, 0);
				check(26, 5, 5);
				require(w(27) == 2 && w(29) == 1);
				check(28, 3, 3);
				check(30, 0, 0);
				check(31, 1, 1);
				require(!w(32) && w(33) == 2 && w(34) == 3 && !w(35));
				check(36, -1, -1);
				check(37, hit->hit->distance, 1);
				for (unsigned k = 0; k < 3; ++k)
					check(38 + k, hit->hit->barycentric[k], k == 0 ? .5 : .25);
				require(!w(41) && !w(42) && w(43) == 1 && w(44) == 3 && w(45) == 5 && w(46) == 4 && w(47) == 1,
				        "triangle predicates");
				require(w(48) == 42);
				check(49, 1, 1);
				check(50, 410, 410);
				check(51, 320, 320);
			}
		}
	}
} // namespace gpu_tests
