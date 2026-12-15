#include <cmath>
#include <limits>
#include <variant>

#include "almond/math/ga/conversions.hpp"
#include "almond/math/ga/ega3.hpp"
#include "runtime_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		namespace cg = ga::cga3;

		auto model_bridges() -> bool
		{
			using From = geometry::frame::Object;
			using To = geometry::frame::World;
			const auto coords = linalg::make_vec<double, From>(2.0, 3.0, 1.0);
			const auto axis = linalg::make_vec<double, From>(1.0, 0.0, 0.0);
			const auto unit = linalg::UnitQuat<double, From, To>::from_axis_angle(axis, 0.75);
			const auto source = ga::to_pga(geometry::Point<double, From>{coords});
			const auto ideal = ga::pga3::Point<double, From>::make(axis, 0.0);
			if (!unit || !source || !ideal)
			{
				return false;
			}
			const geometry::Rigid<double, From, To> rigid{
				*unit, geometry::Displacement<double, To>{linalg::make_vec<double, To>(0.0, 4.0, 1.0)}};
			const auto motor = ga::pga3::Motor<double, From, To>::make(rigid);
			const auto lifted = ga::to_cga(*source);
			const auto rejected = ga::to_cga(*ideal);
			if (!motor || !lifted || rejected)
			{
				return false;
			}
			const auto again = ga::to_pga(*lifted).and_then(
				[](auto value)
				{
					return value.cartesian();
				});
			const auto projected = apply(*motor, *source)
			                           .and_then(
										   [](auto value)
										   {
											   return value.cartesian();
										   });
			const auto mapped = ga::to_cga(*motor).and_then(
				[&](auto map)
				{
					return apply(map, *lifted);
				});
			const auto* actual = mapped ? std::get_if<cg::Point<double, To>>(&*mapped) : nullptr;
			const auto expected = geometry::transform_point(rigid, geometry::Point<double, From>{coords});
			const ga::ega3::Rotor<double, From, To> rotor{*unit};
			const auto rotated = ga::ega3::to_vector(apply(rotor, ga::ega3::from_vector(coords)));
			const auto via_rotor = geometry::Point<double, To>{rotated} + rigid.translation;
			constexpr auto tolerance = 1e-12;
			return again && projected && actual && rejected.error() == NumericError::at_infinity &&
			       linalg::distance(again->coordinates(), coords) < tolerance &&
			       linalg::distance(projected->coordinates(), expected.coordinates()) < tolerance &&
			       linalg::distance(via_rotor.coordinates(), expected.coordinates()) < tolerance &&
			       linalg::distance(actual->cartesian().coordinates(), expected.coordinates()) < tolerance;
		}

		auto conformal_maps() -> bool
		{
			using linalg::make_vec;
			using Point = cg::Point<double>;
			using Map = cg::ConformalMap<double>;
			constexpr auto tolerance = 1e-12;
			const auto origin = *Point::make(geometry::Point<double>{});
			const auto center = *Point::make(geometry::Point<double>{make_vec(1.0, 0.0, 0.0)});
			const auto contact = *Point::make(geometry::Point<double>{make_vec(2.0, 0.0, 0.0)});
			const auto normal = geometry::Normal<double>{make_vec(0.0, 0.0, 1.0)};
			const auto sphere = *cg::Sphere<double>::make(center, 1.0);
			const auto circle = *cg::Circle<double>::make(center, normal, 1.0);
			const auto tangent =
				*cg::TangentAt<double>::make(contact, geometry::Displacement<double>{make_vec(1.0, 1.0, 0.0)});
			const auto inversion = Map::inversion(origin, 1.0);
			if (!inversion)
			{
				return false;
			}
			const auto plane = apply(*inversion, sphere);
			const auto line = apply(*inversion, circle);
			const auto at_infinity = apply(*inversion, origin);
			const auto moved = apply(*inversion, tangent);
			const auto doubled = compose(*inversion, *inversion);
			if (!plane || !line || !at_infinity || !moved || !doubled)
			{
				return false;
			}
			const auto* projected_plane = std::get_if<geometry::Plane<double>>(&*plane);
			const auto* projected_line = std::get_if<geometry::Line<double>>(&*line);
			const auto point_again = apply(*doubled, contact);
			const auto point_zero = apply(*inversion, cg::PointAtInfinity<void>{});
			const auto* recovered = point_again ? std::get_if<Point>(&*point_again) : nullptr;
			const auto* returned_origin = point_zero ? std::get_if<Point>(&*point_zero) : nullptr;
			constexpr auto half = 0.5;
			constexpr auto quarter = 0.25;
			const auto point_on_plane = geometry::Point<double>{make_vec(half, 0.0, 0.0)};
			const geometry::Rigid<double> translated{linalg::UnitQuat<double>::identity(),
			                                         geometry::Displacement<double>{make_vec(1.0, 0.0, 0.0)}};
			const auto similarity = geometry::Similarity<double>::make(translated, 2.0);
			const auto scale_map = similarity.and_then(
				[](auto value)
				{
					return Map::from_similarity(value);
				});
			const auto scaled_sphere = scale_map.and_then(
				[&](auto map)
				{
					return apply(map, sphere);
				});
			const auto* expanded = scaled_sphere ? std::get_if<cg::Sphere<double>>(&*scaled_sphere) : nullptr;
			return projected_plane && projected_line && recovered && returned_origin && expanded &&
			       std::holds_alternative<cg::PointAtInfinity<void>>(*at_infinity) &&
			       linalg::length(returned_origin->cartesian().coordinates()) == 0.0 &&
			       linalg::distance(recovered->cartesian().coordinates(), contact.cartesian().coordinates()) <
			           tolerance &&
			       std::abs(projected_plane->evaluate(point_on_plane)) < tolerance &&
			       std::abs(projected_plane->evaluate(projected_line->origin())) < tolerance &&
			       std::abs(linalg::dot(projected_line->origin().coordinates(), normal.coordinates())) < tolerance &&
			       std::abs(linalg::dot(projected_line->axis().direction().coordinates(), normal.coordinates())) <
			           tolerance &&
			       linalg::distance(moved->contact().cartesian().coordinates(), point_on_plane.coordinates()) <
			           tolerance &&
			       linalg::distance(moved->tangent().coordinates(), make_vec(-quarter, quarter, 0.0)) < tolerance &&
			       expanded->radius() == 2.0 &&
			       linalg::distance(expanded->center().cartesian().coordinates(), make_vec(3.0, 0.0, 0.0)) < tolerance;
		}

		auto conformal_rounds() -> bool
		{
			using linalg::make_vec;
			using Point = cg::Point<double>;
			const auto origin = *Point::make(geometry::Point<double>{});
			const auto first = *Point::make(geometry::Point<double>{make_vec(1.0, 0.0, 0.0)});
			const auto second = *Point::make(geometry::Point<double>{make_vec(0.0, 1.0, 0.0)});
			const auto third = *Point::make(geometry::Point<double>{make_vec(-1.0, 0.0, 0.0)});
			const auto normal = make_vec(0.0, 0.0, 1.0);
			const auto sphere = cg::Sphere<double>::make(origin, 1.0);
			const auto circle = cg::Circle<double>::through(first, second, third);
			const auto degenerate = cg::Circle<double>::through(first, origin, third);
			const auto invalid_radius = cg::Sphere<double>::make(origin, 0.0);
			if (!sphere || !circle || degenerate || invalid_radius)
			{
				return false;
			}
			const auto tangent = cg::tangent_at(*circle, second);
			const auto outside = cg::tangent_at(*circle, origin);
			constexpr auto tolerance = 1e-12;
			return tangent && !outside && sphere->radius() == 1.0 &&
			       linalg::length(circle->center().cartesian().coordinates()) <= tolerance &&
			       std::abs(circle->radius() - 1.0) <= tolerance &&
			       std::abs(linalg::dot(tangent->tangent().coordinates(), normal)) <= tolerance &&
			       std::abs(linalg::dot(tangent->tangent().coordinates(), second.cartesian().coordinates())) <=
			           tolerance;
		}

		template <typename T>
		auto conformal_points() -> bool
		{
			const auto origin = cg::n_origin<T>();
			const auto infinity = cg::n_infinity<T>();
			const auto xyz = linalg::make_vec(T{1}, T{2}, T{3});
			const auto zero = cg::Point<T>::make(geometry::Point<T>{});
			const auto point = cg::Point<T>::make(geometry::Point<T>{xyz});
			if (!point || !zero)
			{
				return false;
			}
			const auto lifted = cg::up(*point);
			const auto zero_lift = cg::up(*zero);
			if (!lifted || !zero_lift)
			{
				return false;
			}
			auto rescaled = *lifted;
			for (auto& coefficient : rescaled.coefficients())
			{
				coefficient *= T{-2};
			}
			const auto recovered = cg::try_down(rescaled);
			const auto ideal = cg::try_down(infinity);
			const auto degenerate = cg::try_down(cg::ConformalVector<T>{});
			constexpr auto expected_product = T{-7};
			constexpr auto tolerance = T{16} * std::numeric_limits<T>::epsilon();
			return geometric_product(origin, origin).coefficient(0) == T{} &&
			       geometric_product(infinity, infinity).coefficient(0) == T{} &&
			       left_contract(origin, infinity).coefficient(0) == T{-1} &&
			       left_contract(*lifted, *zero_lift).coefficient(0) == expected_product && recovered &&
			       linalg::distance(recovered->cartesian().coordinates(), xyz) <= tolerance && !ideal &&
			       ideal.error() == NumericError::at_infinity && !degenerate &&
			       degenerate.error() == NumericError::degenerate;
		}

		auto large_offset() -> bool
		{
			constexpr auto coordinate = 10000.f;
			const auto xyz = linalg::make_vec(coordinate, 0.f, 0.f);
			const auto point = cg::Point<float>::make(geometry::Point<float>{xyz});
			if (!point)
			{
				return false;
			}
			const auto expanded = cg::up(*point);
			return linalg::distance(point->cartesian().coordinates(), xyz) == 0.f && !expanded &&
			       expanded.error() == NumericError::out_of_range;
		}
	} // namespace
	auto cga_applications() -> bool
	{
		return conformal_points<float>() && conformal_points<double>() && large_offset() && conformal_rounds() &&
		       conformal_maps() && model_bridges();
	}
} // namespace almond::math::tests
