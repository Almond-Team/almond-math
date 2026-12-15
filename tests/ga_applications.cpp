#include <numbers>

#include "almond/math/ga/ega3.hpp"
#include "almond/math/ga/pga3.hpp"
#include "runtime_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		auto projective_motor() -> bool
		{
			using namespace ga::pga3;
			const auto z_axis = linalg::make_vec(0.0, 0.0, 1.0);
			const auto x_axis = linalg::make_vec(1.0, 0.0, 0.0);
			const auto rotation = linalg::UnitQuat<double>::from_axis_angle(z_axis, std::numbers::pi_v<double> / 2.0);
			const auto rotation2 = linalg::UnitQuat<double>::from_axis_angle(x_axis, std::numbers::pi_v<double> / 2.0);
			if (!rotation || !rotation2)
			{
				return false;
			}
			const auto translation = geometry::Displacement<double>{linalg::make_vec(1.0, 2.0, 3.0)};
			const auto first = Motor<double>::make({*rotation, translation});
			const auto second = Motor<double>::make({*rotation2, {}});
			const auto point = Point<double>::make(x_axis);
			const auto other = Point<double>::make(linalg::Vec3<double>{});
			const auto plane = Plane<double>::make(geometry::Normal<double>{z_axis}, 0.0);
			if (!first || !second || !point || !other || !plane)
			{
				return false;
			}
			const auto motor = compose(*second, *first);
			const auto line = join(*point, *other);
			if (!motor || !line)
			{
				return false;
			}
			const auto norm = geometric_product(motor->coefficients(), reverse(motor->coefficients()));
			const auto moved = apply(*motor, *point);
			const auto moved_plane = apply(*motor, *plane);
			const auto moved_line = apply(*motor, *line);
			const auto cartesian = moved.and_then(
				[](auto value)
				{
					return value.cartesian();
				});
			const auto coefficients = ga::to_dense(motor->coefficients());
			const auto full_point = ga::to_dense(point->coefficients());
			const auto dense_image =
				geometric_product(geometric_product(coefficients, full_point), reverse(coefficients));
			const auto dense_point = Point<double>::from_coefficients(ga::project<7, 11, 13, 14>(dense_image))
			                             .and_then(
											 [](auto value)
											 {
												 return value.cartesian();
											 });
			const geometry::Point<double> input{x_axis};
			const auto expected =
				geometry::transform_point(second->to_rigid(), geometry::transform_point(first->to_rigid(), input));
			const auto slice =
				Plane<double>::make(geometry::Normal<double>{z_axis}, -linalg::dot(expected.coordinates(), z_axis));
			if (!moved_line || !slice)
			{
				return false;
			}
			const auto line_point = meet(*moved_line, *slice)
			                            .and_then(
											[](auto value)
											{
												return value.cartesian();
											});
			constexpr auto tolerance = 1e-12;
			for (auto mask : norm.support)
			{
				const auto target = mask == 0 ? 1.0 : 0.0;
				if (std::abs(norm.coefficient(mask) - target) > tolerance)
				{
					return false;
				}
			}
			return cartesian && dense_point && moved_plane && line_point &&
			       linalg::distance(cartesian->coordinates(), expected.coordinates()) < tolerance &&
			       linalg::distance(dense_point->coordinates(), expected.coordinates()) < tolerance &&
			       std::abs(incidence(*moved_plane, *moved)) < tolerance &&
			       linalg::distance(line_point->coordinates(), expected.coordinates()) < tolerance;
		}

		auto projective_incidence() -> bool
		{
			using namespace ga::pga3;
			const auto x_axis = geometry::Normal<double>{linalg::make_vec(1.0, 0.0, 0.0)};
			const auto y_axis = geometry::Normal<double>{linalg::make_vec(0.0, 1.0, 0.0)};
			const auto z_axis = geometry::Normal<double>{linalg::make_vec(0.0, 0.0, 1.0)};
			const auto x_plane = Plane<double>::make(x_axis, -1.0);
			const auto parallel = Plane<double>::make(x_axis, -2.0);
			const auto y_plane = Plane<double>::make(y_axis, -2.0);
			const auto z_plane = Plane<double>::make(z_axis, -3.0);
			const auto first = Point<double>::make(linalg::make_vec(1.0, 2.0, 0.0));
			const auto second = Point<double>::make(linalg::make_vec(1.0, 2.0, 1.0));
			const auto off_line = Point<double>::make(linalg::Vec3<double>{});
			if (!x_plane || !parallel || !y_plane || !z_plane || !first || !second || !off_line)
			{
				return false;
			}
			const auto line_from_planes = meet(*x_plane, *y_plane);
			const auto line_from_points = join(*first, *second);
			const auto ideal = meet(*x_plane, *parallel);
			const auto coincident = meet(*x_plane, *x_plane);
			if (!line_from_points || !line_from_planes || !ideal || coincident)
			{
				return false;
			}
			const auto crossing = meet(*line_from_planes, *z_plane)
			                          .and_then(
										  [](auto point)
										  {
											  return point.cartesian();
										  });
			const auto joined = join(*off_line, *line_from_points);
			constexpr auto z_expected = 3.0;
			const auto expected = linalg::make_vec(1.0, 2.0, z_expected);
			return ideal->ideal() && !line_from_planes->ideal() && crossing && joined &&
			       linalg::distance(crossing->coordinates(), expected) == 0.0 && incidence(*joined, *first) == 0.0 &&
			       incidence(*joined, *second) == 0.0 && incidence(*joined, *off_line) == 0.0 &&
			       coincident.error() == NumericError::degenerate;
		}

		auto projective_primitives() -> bool
		{
			using namespace ga::pga3;
			const auto x_axis = linalg::make_vec(1.0, 0.0, 0.0);
			const auto point = Point<double>::make(scale(x_axis, 2.0), 2.0);
			const auto ideal = Point<double>::make(x_axis, 0.0);
			const auto zero = Point<double>::make(linalg::Vec3<double>{}, 0.0);
			const auto plane = Plane<double>::make(geometry::Normal<double>{x_axis}, -1.0);
			const auto invalid_line = Line<double>::from_coefficients(Line<double>::Coefficients{{1, 0, 0, 0, 0, 1}});
			if (!point || !ideal || zero || !plane || invalid_line)
			{
				return false;
			}
			const auto cartesian = point->cartesian();
			const auto at_infinity = ideal->cartesian();
			return cartesian && linalg::distance(cartesian->coordinates(), x_axis) == 0.0 &&
			       incidence(*plane, *point) == 0.0 && incidence(*plane, *ideal) == 1.0 && !at_infinity &&
			       at_infinity.error() == NumericError::at_infinity;
		}

		auto euclidean_rotors() -> bool
		{
			using namespace ga::ega3;
			constexpr Even<double> first_axis{{0.0, 0.0, 0.0, -1.0}};
			constexpr Even<double> second_axis{{0.0, 0.0, 1.0, 0.0}};
			static_assert(ga::geometric_product(first_axis, second_axis).coefficient(3) == -1.0);
			const auto x_axis = linalg::make_vec(1.0, 0.0, 0.0);
			const auto y_axis = linalg::make_vec(0.0, 1.0, 0.0);
			const auto angle = std::numbers::pi_v<double> / 2.0;
			const auto first = linalg::UnitQuat<double>::from_axis_angle(x_axis, angle);
			const auto second = linalg::UnitQuat<double>::from_axis_angle(y_axis, angle);
			if (!first || !second)
			{
				return false;
			}
			const Rotor<double> rotor_first{*first};
			const Rotor<double> rotor_second{*second};
			const auto rotor = compose(rotor_second, rotor_first);
			const auto expected = linalg::rotate(*second, linalg::rotate(*first, y_axis));
			const auto input = from_vector(y_axis);
			const auto coefficients = rotor.coefficients();
			const auto sandwich =
				ga::geometric_product(ga::geometric_product(coefficients, input), ga::reverse(coefficients));
			auto negative = coefficients;
			for (auto& coefficient : negative.coefficients())
			{
				coefficient = -coefficient;
			}
			const auto opposite_sign = Rotor<double>::from_coefficients(negative);
			constexpr auto tolerance = 1e-12;
			return opposite_sign && linalg::distance(to_vector(ga::project<1, 2, 4>(sandwich)), expected) < tolerance &&
			       linalg::distance(to_vector(apply(rotor, input)), expected) < tolerance &&
			       linalg::distance(to_vector(apply(*opposite_sign, input)), expected) < tolerance &&
			       linalg::distance(to_vector(apply(compose(rotor_first, rotor_second), input)), expected) > tolerance;
		}
	} // namespace
	auto ga_applications() -> bool
	{
		return euclidean_rotors() && projective_primitives() && projective_incidence() && projective_motor();
	}
} // namespace almond::math::tests
