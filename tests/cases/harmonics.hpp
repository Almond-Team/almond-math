#pragma once
#include "almond/math/spectral/sh/basis.hpp"
namespace almond::math::tests::cases::harmonics
{
	using D = geometry::Direction<double>;
	inline const std::array directions{
		D{linalg::make_vec(1., 0., 0.)},  D{linalg::make_vec(0., 1., 0.)},  D{linalg::make_vec(0., 0., 1.)},
		D{linalg::make_vec(-1., 0., 0.)}, D{linalg::make_vec(0., -1., 0.)}, D{linalg::make_vec(0., 0., -1.)},
		D{linalg::make_vec(1., 2., -2.)}, D{linalg::make_vec(-4., 3., 1.)}, D{linalg::make_vec(.01, .02, 1.)}};
	// Independent normalized Rodrigues polynomials through degree 3, with real sin/cos modes.
	inline auto reference(D direction, std::size_t l, int m) -> double
	{
		auto d = *linalg::try_normalize(direction.coordinates());
		const int k = std::abs(m);
		const double z = d[2], r = std::hypot(d[0], d[1]), phi = std::atan2(d[1], d[0]);
		const std::array<std::array<double, 4>, 4> derivative{
			{{1, 0, 0, 0},
			 {z, 1, 0, 0},
			 {(3 * z * z - 1) / 2, 3 * z, 3, 0},
			 {(5 * z * z * z - 3 * z) / 2, (15 * z * z - 3) / 2, 15 * z, 15}}};
		const auto ell = static_cast<int>(l);
		const double norm =
			std::sqrt((2 * ell + 1) * std::tgamma(ell - k + 1) / (4 * std::numbers::pi * std::tgamma(ell + k + 1)));
		return norm * derivative[l][static_cast<std::size_t>(k)] * std::pow(-r, k) *
		       (m == 0 ? 1. : std::numbers::sqrt2 * (m < 0 ? std::sin(k * phi) : std::cos(k * phi)));
	}
} // namespace almond::math::tests::cases::harmonics
