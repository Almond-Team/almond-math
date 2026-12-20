#include <cstdio>

#ifdef ALMOND_MATH_TEST_KLEIN
#include <klein/exp_log.hpp>
#endif

#include "almond/math/ga/pga3.hpp"
#include "almond/math/geometry/interpolation.hpp"
#include "runtime_cases.hpp"

namespace
{
	auto picking() -> bool
	{
		using namespace almond::math;
		namespace pga = ga::pga3;
		namespace g = geometry;
		const auto point = [](double x, double y, double z)
		{
			return pga::Point<double>::make(linalg::make_vec(x, y, z));
		};
		const auto p0 = point(0, 0, 2);
		const auto p1 = point(1, 0, 2);
		const auto p2 = point(0, 1, 2);
		const auto edge = pga::join(*p0, *p1);
		const auto plane = pga::join(*p2, *edge);
		const auto ray = [](double z, double dx, double dz)
		{
			const auto axis = g::UnitDirection<double>::make(g::Direction<double>{linalg::make_vec(dx, 0.0, dz)});
			return *g::Ray<double>::make(g::Point<double>{linalg::make_vec(0.25, 0.25, z)}, *axis);
		};
		const auto finite = pga::meet(ray(0.0, 0.0, 1.0), *plane);
		const auto ideal = pga::meet(ray(0.0, 1.0, 0.0), *plane);
		const auto coplanar = pga::meet(ray(2.0, 1.0, 0.0), *plane);
		const auto behind = pga::meet(ray(4.0, 0.0, 1.0), *plane);
		constexpr ga::SparseMV<ga::Pga3<>, double, 2> e1{{1.0}};
		// In the ordered basis (e0,e1,e2,e3), moving e1 past e0 contributes one minus sign.
		static_assert(pga::right_complement(e1).coefficient(13) == -1.0);
		return finite && finite->hit && finite->hit->distance == 2.0 && ideal && ideal->projective &&
		       ideal->projective->ideal() && ideal->relation == g::PlaneRelation::parallel && coplanar &&
		       coplanar->relation == g::PlaneRelation::coplanar && behind && behind->projective && !behind->hit &&
		       behind->relation == g::PlaneRelation::behind_ray;
	}
	auto screw_motion() -> bool
	{
		using namespace almond::math;
		namespace pga = ga::pga3;
		namespace g = geometry;
		const auto point = g::Point<double>{linalg::make_vec(3.0, 0.0, 0.0)};
		const auto start = g::Rigid<double>{linalg::UnitQuat<double>::identity(),
		                                    g::Displacement<double>{linalg::make_vec(1.0, -0.5, 0.0)}};
		const auto relative_rotation =
			*linalg::UnitQuat<double>::from_axis_angle(linalg::make_vec(0.0, 0.0, 1.0), std::numbers::pi - 1e-8);
		const auto about = *g::rigid_about(g::Point<double>{linalg::make_vec(2.0, -0.5, 0.0)}, relative_rotation);
		const auto end = g::compose(start, about);
		const auto a = *pga::Motor<double>::make(start);
		const auto b = *pga::Motor<double>::make(end);
		const auto m = pga::sclerp(a, b, 0.5);
		const auto expected_rotation = *linalg::UnitQuat<double>::from_axis_angle(linalg::make_vec(0.0, 0.0, 1.0),
		                                                                          (std::numbers::pi - 1e-8) * 0.5);
		const auto expected_offset =
			*g::rigid_about(g::Point<double>{linalg::make_vec(2.0, -0.5, 0.0)}, expected_rotation);
		const auto expected = g::transform_point(g::compose(start, expected_offset), point);
		const auto moving =
			pga::sclerp(*pga::Motor<double>::make(g::Rigid<double>{linalg::UnitQuat<double>::identity(), {}}), a, 0.5);
		const auto flipped_rotation = *linalg::UnitQuat<double>::from_quat(-end.rotation.raw());
		const auto flipped =
			pga::sclerp(a, *pga::Motor<double>::make(g::Rigid<double>{flipped_rotation, end.translation}), 0.5);
		if (!m || !moving || !flipped)
		{
			return false;
		}
		const auto actual = g::transform_point(m->to_rigid(), point);
#ifdef ALMOND_MATH_TEST_KLEIN
		const auto adapt = [](const pga::Motor<double>& value)
		{
			const auto coefficients = value.coefficients();
			const auto at = [&](std::size_t mask)
			{
				return static_cast<float>(coefficients.coefficient(mask));
			};
			return kln::motor(at(0), at(12), -at(10), at(6), at(3), at(5), at(9), at(15));
		};
		const auto ordinary = *linalg::UnitQuat<double>::from_axis_angle(linalg::make_vec(0.0, 0.0, 1.0), 0.8);
		const auto ordinary_about = *g::rigid_about(g::Point<double>{linalg::make_vec(2.0, -0.5, 0.0)}, ordinary);
		auto relative = adapt(*pga::Motor<double>::make(ordinary_about));
		relative.normalize();
		const auto reference = adapt(a)(kln::exp(kln::log(relative) * 0.5F)(kln::point(3.0F, 0.0F, 0.0F)));
		const auto ordinary_end = *pga::Motor<double>::make(g::compose(start, ordinary_about));
		const auto ordinary_mid = pga::sclerp(a, ordinary_end, 0.5);
		const auto ordinary_point = g::transform_point(ordinary_mid->to_rigid(), point);
		if (std::abs(static_cast<double>(reference.x()) - ordinary_point.coordinates().at({0})) > 1e-5 ||
		    std::abs(static_cast<double>(reference.y()) - ordinary_point.coordinates().at({1})) > 1e-5)
		{
			std::fprintf(stderr, "Klein reference (%g, %g), rigid motion (%g, %g).\n",
			             static_cast<double>(reference.x()), static_cast<double>(reference.y()),
			             ordinary_point.coordinates().at({0}), ordinary_point.coordinates().at({1}));
			return false;
		}
#endif
		return linalg::distance(actual.coordinates(), expected.coordinates()) < 2e-14 &&
		       linalg::distance(actual.coordinates(), g::transform_point(flipped->to_rigid(), point).coordinates()) <
		           2e-14 &&
		       moving->to_rigid().translation.coordinates().at({0}) == 0.5;
	}
} // namespace

auto almond::math::tests::pga3_consumer() -> bool
{
	using namespace almond::math;
	const auto axis = linalg::make_vec(1.f, 0.f, 0.f);
	const geometry::Rigid<float> translation{linalg::UnitQuat<float>::identity(), geometry::Displacement<float>{axis}};
	const auto motor = ga::pga3::Motor<float>::make(translation);
	const auto source = ga::pga3::Point<float>::make(linalg::Vec3<float>{});
	if (!motor || !source)
	{
		return false;
	}
	const linalg::Quat<float> q = translation.rotation.raw();
	const numbers::DualQuat<float> raw{q, linalg::Quat<float>{0.f, axis} * q * 0.5f};
	const auto checked = ga::pga3::try_motor<void>(raw);
	if (!checked || ga::pga3::to_dual_quat(*motor) != raw)
	{
		return false;
	}
	const auto output = apply(*checked, *source)
	                        .and_then(
								[](auto value)
								{
									return value.cartesian();
								});
	return output && linalg::dot(output->coordinates(), axis) == 1.f && picking() && screw_motion();
}
