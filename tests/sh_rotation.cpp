#include "almond/math/ga/ega3.hpp"
#include "almond/math/spectral/sh/rotation.hpp"
#include "cases/harmonics.hpp"
#include "harmonic_cases.hpp"
namespace almond::math::tests
{
	auto sh_rotation() -> bool
	{
		using namespace cases::harmonics;
		using R = lie::SO<3, double>;
		using Q = linalg::UnitQuat<double>;
		const auto q = Q::from_axis_angle(linalg::make_vec(1., 2., 3.), .93).value();
		const auto q2 = Q::from_axis_angle(linalg::make_vec(-3., .5, 1.), -.6).value();
		const auto a = R::from_matrix(linalg::to_matrix(q)).value();
		const auto b = R::from_matrix(linalg::to_matrix(q2)).value();
		const auto ab = lie::compose(b, a).value();
		const auto inverse = lie::inverse(a).value();
		const auto rotor = ga::ega3::Rotor<double>{q}.coefficients();
		constexpr unsigned L = 9, n = *sh::size(L);
		using Buffer = std::array<double, 2uz * n>;
		const auto first = sh::Rotation::make(L, a).value();
		const auto second = sh::Rotation::make(L, b).value();
		const auto composed = sh::Rotation::make(L, ab).value();
		const auto back = sh::Rotation::make(L, inverse).value();
		auto rotate = [](const sh::Rotation& r, const Buffer& x, Buffer& y)
		{
			return r.apply(*MatrixView<const double>::make(std::span{x}, n, 2, 2, 1),
			               *MatrixView<double>::make(std::span{y}, n, 2, 2, 1));
		};
		Buffer x{}, ra{}, rb{}, rc{}, restored{};
		for (unsigned i = 0; i < 2 * n; ++i)
			x[i] = std::sin(double(i) * .27);
		if (!rotate(first, x, ra) || !rotate(second, ra, rb) || !rotate(composed, x, rc) ||
		    !rotate(back, ra, restored) || rotate(first, x, x))
			return false;
		for (unsigned i = 0; i < 2 * n; ++i)
			if (std::abs(x[i] - restored[i]) > 1e-12 || std::abs(rb[i] - rc[i]) > 1e-12)
				return false;
		for (auto dir : directions)
		{
			const auto u = dir.coordinates();
			const auto v = inverse.apply(u);
			const auto sandwich =
				ga::geometric_product(ga::geometric_product(ga::reverse(rotor), ga::ega3::from_vector(u)), rotor);
			const auto ega = ga::ega3::to_vector(ga::project<1, 2, 4>(sandwich));
			if (linalg::length(ega - v) > 1e-13 || linalg::length(linalg::rotate(linalg::inverse(q), u) - v) > 1e-13)
				return false;
			std::array<double, n> y, z;
			if (!sh::basis(L, dir, y) || !sh::basis(L, D{v}, z))
				return false;
			for (unsigned l = 0; l <= L; ++l)
				for (unsigned c = 0; c < 2; ++c)
				{
					double change = 0, energy = 0;
					for (unsigned k = l * l; k < (l + 1) * (l + 1); ++k)
					{
						const auto i = k * 2 + c;
						change += y[k] * ra[i] - z[k] * x[i];
						energy += x[i] * x[i] - ra[i] * ra[i];
					}
					if (std::abs(change) > 1e-12 || std::abs(energy) > 1e-12)
						return false;
				}
		}
		return true;
	}
} // namespace almond::math::tests
