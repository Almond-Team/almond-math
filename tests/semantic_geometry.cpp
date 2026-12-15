#include <array>
#include <concepts>
#include <cstdint>
#include <numbers>
#include <span>

#include "almond/math/geometry/affine.hpp"
#include "almond/math/geometry/mesh_view.hpp"
#include "almond/math/geometry/primitives.hpp"
#include "almond/math/geometry/trs.hpp"
#include "runtime_cases.hpp"

namespace
{
	using namespace almond::math::geometry;
	using almond::math::linalg::dot;
	using almond::math::linalg::make_vec;
	using WorldPoint = Point<float, frame::World>;
	using ModelPoint = Point<float, frame::Object>;
	using Delta = Displacement<float, frame::World>;
	using WorldNormal = Normal<float, frame::World>;
	using WorldVelocity = Velocity<float, frame::World>;

	template <typename A, typename B>
	concept Addable = requires(A a, B b) { a + b; };

	template <typename A, typename B>
	concept Subtractable = requires(A a, B b) { a - b; };

	template <typename A, typename B>
	concept Dottable = requires(A a, B b) { dot(a, b); };

	static_assert(!Addable<WorldPoint, WorldPoint>);
	static_assert(!Addable<WorldNormal, WorldVelocity>);
	static_assert(!Subtractable<WorldPoint, ModelPoint>);
	static_assert(!Dottable<WorldPoint, WorldPoint>);
	static_assert(!std::convertible_to<WorldVelocity, Direction<float, frame::World>>);
	static_assert(std::same_as<decltype(WorldPoint{} - WorldPoint{}), Delta>);
	static_assert(std::same_as<decltype(WorldPoint{} + Delta{}), WorldPoint>);

	constexpr auto displacement_round_trip() -> bool
	{
		const auto axis = make_vec<float, frame::World>(1.f, 0.f, 0.f);
		const WorldPoint start;
		const WorldPoint end{axis};
		const auto translated = start + (end - start);
		return dot(translated.coordinates(), axis) == 1.f && pair(WorldNormal{axis}, end - start) == 1.f;
	}
	static_assert(displacement_round_trip());

	constexpr auto mesh_borrows_arrays() -> bool
	{
		using namespace almond::math;
		using Borrowed = PointSetView<const float, frame::World>;
		const auto axis = make_vec<float, frame::World>(1.f, 0.f, 0.f);
		std::array positions{WorldPoint{}, WorldPoint{axis}, WorldPoint{}};
		constexpr std::array<std::uint32_t, 3> good_indices{0, 1, 2};
		constexpr std::array<std::uint32_t, 3> bad_indices{0, 1, 3};
		const auto aos = Borrowed::AoS::make(std::span<const WorldPoint, 3>{positions}, positions.size());
		if (!aos)
		{
			return false;
		}
		const auto view = Borrowed::from_aos(*aos);
		const auto mesh = MeshView<float, frame::World>::make(view, std::span{good_indices});
		const auto invalid = MeshView<float, frame::World>::make(view, std::span{bad_indices});
		if (!mesh || invalid)
		{
			return false;
		}
		positions.back() = WorldPoint{scale(axis, 2.f)};
		constexpr std::array coords{0.f, 1.f, 2.f};
		const auto column = StridedSpan<const float>::make(std::span{coords}, coords.size());
		const auto shorter = StridedSpan<const float>::make(std::span{coords}.first<1>(), 1);
		return dot(mesh->vertices(0).back().coordinates(), axis) == 2.f && column && shorter &&
		       !Borrowed::from_soa({*column, *shorter, *column}) &&
		       Borrowed::from_soa({*column, *column, *column})->size() == coords.size();
	}
	static_assert(mesh_borrows_arrays());

	auto affine_actions() -> bool
	{
		using namespace almond::math;
		using namespace almond::math::geometry;
		using Source = frame::Object;
		using Target = frame::World;
		using Map = Affine<double, Source, Target>;
		Map map;
		map.linear(0, 0) = -2.0;
		map.linear(1, 1) = 4.0;
		map.linear(2, 2) = 1.0;
		map.translation = Displacement<double, Target>{make_vec<double, Target>(3.0, 0.0, 0.0)};
		const auto coordinates = make_vec<double, Source>(1.0, 1.0, 0.0);
		const Point<double, Source> point{coordinates};
		const Displacement<double, Source> delta{coordinates};
		const Normal<double, Source> normal{coordinates};
		const auto plane = Plane<double, Source>::make(normal, -2.0);
		const auto moved_point = transform_point(map, point);
		const auto moved_delta = transform_displacement(map, delta);
		const auto moved_normal = transform_normal(map, normal);
		const auto moved_plane = plane.and_then(
			[&map](const auto& value)
			{
				return transform_plane(map, value);
			});
		const auto direction = transform_direction(map, Direction<double, Source>{coordinates});
		const auto velocity = transform_velocity(map, Velocity<double, Source>{coordinates});
		const auto x_axis = make_vec<double, Target>(1.0, 0.0, 0.0);
		map.linear(2, 2) = 0.0;
		const auto singular = transform_normal(map, normal);
		return moved_normal && moved_plane && !singular && singular.error() == NumericError::singular &&
		       pair(*moved_normal, moved_delta) == pair(normal, delta) && moved_plane->evaluate(moved_point) == 0.0 &&
		       dot(moved_point.coordinates(), x_axis) == 1.0 && dot(direction.coordinates(), x_axis) == -2.0 &&
		       dot(velocity.coordinates(), x_axis) == -2.0;
	}

	auto ordered_transforms() -> bool
	{
		using namespace almond::math;
		using namespace almond::math::geometry;
		using linalg::UnitQuat;
		const auto z_axis = make_vec(0.0, 0.0, 1.0);
		const auto rotation = UnitQuat<double>::from_axis_angle(z_axis, std::numbers::pi_v<double> / 4.0);
		if (!rotation)
		{
			return false;
		}
		const auto x_axis = make_vec(1.0, 0.0, 0.0);
		const Point<double> point{x_axis};
		const auto opposite_factors = make_vec(-2.0, 1.0, 1.0);
		const auto factors = make_vec(2.0, 1.0, 1.0);
		const TRS<double> first{{*rotation, {}}, make_vec(1.0, 1.0, 1.0)};
		const TRS<double> last{{UnitQuat<double>::identity(), {}}, factors};
		const TRS<double> trs{{*rotation, {}}, factors};
		const TSR<double> tsr{{*rotation, {}}, factors};
		const TRS<double> reflected{{*rotation, {}}, opposite_factors};
		const auto combined = compose(last, first);
		const auto decomposition = try_decompose_trs(combined);
		const auto reflected_decomposition = try_decompose_trs(to_affine(reflected));
		const auto expected = transform_point(last, transform_point(first, point));
		constexpr auto tolerance = 1e-12;
		return !decomposition && decomposition.error() == NumericError::shear && reflected_decomposition &&
		       linalg::distance(transform_point(combined, point).coordinates(), expected.coordinates()) < tolerance &&
		       linalg::distance(transform_point(tsr, point).coordinates(), expected.coordinates()) < tolerance &&
		       linalg::distance(transform_point(trs, point).coordinates(), expected.coordinates()) > tolerance &&
		       linalg::distance(transform_point(*reflected_decomposition, point).coordinates(),
		                        transform_point(reflected, point).coordinates()) < tolerance;
	}
} // namespace

namespace almond::math::tests
{
	auto geometry_primitives() -> bool
	{
		const auto axis = make_vec<float, frame::World>(1.f, 0.f, 0.f);
		const WorldPoint origin;
		const WorldPoint end{axis};
		const WorldPoint off_axis{make_vec<float, frame::World>(0.f, 1.f, 0.f)};
		const auto line = Line<float, frame::World>::through(origin, end);
		const auto segment = Segment<float, frame::World>::make(origin, end);
		const auto plane = Plane<float, frame::World>::make(WorldNormal{axis}, -1.f);
		const auto triangle = Triangle<float, frame::World>::make(origin, end, off_axis);
		const auto bad_line = Line<float, frame::World>::through(origin, origin);
		const auto bad_plane = Plane<float, frame::World>::make(WorldNormal{}, 0.f);
		const auto bad_tri = Triangle<float, frame::World>::make(origin, end, end + Delta{axis});
		if (!line || !segment || !plane || !triangle || bad_line || bad_plane || bad_tri)
		{
			return false;
		}
		const auto ray = Ray<float, frame::World>::make(origin, line->axis());
		if (!ray)
		{
			return false;
		}
		const auto outside = ray->at(-1.f);
		const auto on_ray = ray->at(2.f);
		const auto first = segment->at(0.f);
		const auto last = segment->at(1.f);
		return affine_actions() && ordered_transforms() && !outside && on_ray && first && last &&
		       dot(on_ray->coordinates(), axis) == 2.f && dot(first->coordinates(), axis) == 0.f &&
		       dot(last->coordinates(), axis) == 1.f && plane->evaluate(end) == 0.f &&
		       bad_tri.error() == NumericError::degenerate;
	}
} // namespace almond::math::tests
