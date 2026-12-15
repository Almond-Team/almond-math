#include <cmath>

#include "almond/math/ga/ega3.hpp"
#include "runtime_cases.hpp"

auto almond::math::tests::ega3_consumer() -> bool
{
	using namespace almond::math;
	const ga::ega3::Rotor<float> rotor{linalg::UnitQuat<float>::identity()};
	const auto axis = ga::ega3::from_vector(linalg::make_vec(1.f, 0.f, 0.f));
	namespace ega = ga::ega3;
	using Direction = geometry::Direction<double>;
	const auto from = linalg::make_vec(1.0, 0.0, 0.0);
	const auto to = linalg::make_vec(-1.0, 1e-10, 0.0);
	const auto correction = ega::rotation_between(Direction{from}, Direction{to});
	const auto classic = linalg::rotation_between(from, to);
	const auto opposite = ega::rotation_between(Direction{from}, Direction{-from});
	if (!correction || !classic || !opposite || apply(rotor, axis).coefficient(1) != 1.f)
	{
		return false;
	}
	const auto analytically_expected = *linalg::try_normalize(to);
	const auto adjusted = ega::apply(*correction, Direction{from}).coordinates();
	auto negative = correction->coefficients();
	for (auto& coefficient : negative.coefficients())
	{
		coefficient = -coefficient;
	}
	const auto flipped = ega::Rotor<double>::from_coefficients(negative);
	const auto norm = ga::geometric_product(correction->coefficients(), ga::reverse(correction->coefficients()));
	return flipped && std::abs(norm.coefficient(0) - 1.0) < 1e-15 &&
	       linalg::distance(adjusted, analytically_expected) < 1e-14 &&
	       linalg::distance(adjusted, linalg::rotate(*classic, from)) < 1e-15 &&
	       linalg::distance(ega::apply(*flipped, Direction{from}).coordinates(), adjusted) < 1e-15 &&
	       linalg::distance(ega::apply(*opposite, Direction{from}).coordinates(), -from) < 1e-15;
}
