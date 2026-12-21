#pragma once
#include "almond/math/linalg/quaternion.hpp"
#include "almond/math/sampling/geometric.hpp"
#include "almond/math/spectral/sh/rotation.hpp"
namespace almond::math::tests::cases::harmonics
{
	constexpr unsigned count = 4096;
	constexpr double weight = 4 * std::numbers::pi / count;
	inline auto direction(unsigned index)
	{
		return sampling::Geometric<>::sphere({}, (double(index) + .5) / count, double((index * 1597) % count) / count)
		    .value()
		    .value;
	}
	inline auto signal(const geometry::Direction<double>& d)
	{
		return 1. + .25 * d.coordinates()[0];
	}
	inline auto coefficients()
	{
		std::array<double, 16> x{};
		x[0] = std::sqrt(4 * std::numbers::pi);
		x[3] = -.25 * std::sqrt(4 * std::numbers::pi / 3);
		return x;
	}
	inline auto rotation()
	{
		const auto q = linalg::UnitQuat<double>::from_axis_angle(linalg::make_vec(2., -3., 1.), 1.2).value();
		return lie::SO<3, double>::from_matrix(linalg::to_matrix(q)).value();
	}
} // namespace almond::math::tests::cases::harmonics
