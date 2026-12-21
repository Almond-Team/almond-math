#include <array>
#include <numbers>

#include "almond/math/probability/mixed_law.hpp"
#include "almond/math/probability/pushforward.hpp"

namespace almond::math::tests
{
	namespace
	{
		using namespace probability;
		using Area = Density<Measure::area>;
		using Angle = Density<Measure::solid_angle>;
		template <class A, class B>
		concept Combinable = requires(A a, B b) { combine(a, b); };
		static_assert(Combinable<Area, Area> && !Combinable<Area, Angle> && !Combinable<Angle, Mass<>> &&
		              !Combinable<Mass<>, Area> && !Combinable<Area, LogWeight<Measure::area>>);
		static_assert(!std::convertible_to<Mass<>, double>);
		constexpr Support sphere{1, 1}, surface{2, 4};
		constexpr auto p = Area::make(surface, 0.1);
		static_assert(combine(p, Area::make({2, 5}, .1)).status() == WeightStatus::incompatible);
		static_assert(!Mass<>::make(surface, 1.1).valid() && Area::make(surface, 1.1).valid());
		static_assert(!Area::make(surface, -1).valid() &&
		              !Area::make(surface, std::numeric_limits<double>::quiet_NaN()).valid());
		auto atoms() -> bool
		{
			using Direction = std::array<double, 3>;
			using Law = MixedLaw<Direction, Measure::solid_angle>;
			const Direction north{0, 0, 1};
			const std::array events{Law::Atom{north, Mass<>::make(sphere, .125)},
			                        Law::Atom{north, Mass<>::make(sphere, .125)}};
			auto law = Law::make(sphere, events);
			if (!law || law->continuous_mass().value() != .75 || Law::make(surface, events))
				return false;
			const auto uniform = Angle::make(sphere, 1 / (4 * std::numbers::pi));
			const auto value = law->evaluate(north, uniform);
			const auto other = law->evaluate({1, 0, 0}, uniform);
			const std::array excessive{Law::Atom{north, Mass<>::make(sphere, 1)}, events[0]};
			return value.atom.value() == .25 && value.continuous.value() > 0 &&
			       std::abs(value.atom.value() + 4 * std::numbers::pi * value.continuous.value() - 1) < 1e-14 &&
			       other.atom.status() == WeightStatus::outside &&
			       other.continuous.value() == value.continuous.value() && !Law::make(sphere, excessive);
		}
		auto projection() -> bool
		{
			const std::array hits{AreaHit{p, 2., -1.}, AreaHit{p, 1., 1.}};
			const auto all = project_area<double>(hits, surface, sphere, Visibility::all);
			const auto near = project_area<double>(hits, surface, sphere, Visibility::nearest);
			return all.value() == .5 && near.value() == .1 && all.support() == sphere &&
			       change_measure<Measure::solid_angle>(p, sphere, -.25).value() == .4 &&
			       change_measure<Measure::volume>(p, sphere, std::numeric_limits<double>::infinity()).status() ==
			           WeightStatus::invalid &&
			       area_to_solid_angle(AreaHit{p, 0., 1.}, sphere).status() == WeightStatus::singular &&
			       area_to_solid_angle(AreaHit{p, 1., 0.}, sphere).status() == WeightStatus::singular &&
			       area_to_solid_angle(AreaHit{Area::outside(surface), 0., 0.}, sphere).status() ==
			           WeightStatus::outside &&
			       project_area<double>(hits, sphere, sphere, Visibility::all).status() == WeightStatus::incompatible &&
			       project_area<double>({}, surface, sphere, Visibility::all).status() == WeightStatus::outside;
		}
	} // namespace
	auto univariate_laws() -> bool;
	auto count_laws() -> bool;
	auto categorical_law() -> bool;
	auto continuous_laws() -> bool;
	auto gamma_laws() -> bool;
	auto directional_law() -> bool;
	auto law_composition() -> bool;
	auto multivariate_law() -> bool;
	auto streaming_moments() -> bool;
	auto histogram_cases() -> bool;
	auto probability_measures() -> bool
	{
		if (!univariate_laws() || !count_laws() || !categorical_law() || !continuous_laws() || !gamma_laws() ||
		    !directional_law() || !law_composition() || !multivariate_law() || !streaming_moments() ||
		    !histogram_cases())
			return false;
		const auto zero = log_weight(Area::outside(surface));
		return zero.value == -std::numeric_limits<double>::infinity() && zero.status == WeightStatus::outside &&
		       log_weight(Area::make(surface, 0)).status == WeightStatus::inside &&
		       log_weight(p).value == std::log(.1) && atoms() && projection();
	}
} // namespace almond::math::tests
