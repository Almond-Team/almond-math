#include <algorithm>
#include <ceres/cubic_interpolation.h>
#include <ceres/polynomial.h>
#include <cstdio>

#include "almond/math/interpolation/grid.hpp"
#include "almond/math/polynomial.hpp"

auto polynomial_ceres() -> bool
{
	using namespace almond::math::polynomial;
	using namespace almond::math::interpolation;
	const std::array nodes{0., 1., 2., 3.};
	std::array<double, 16> samples{};
	for (unsigned i = 0; i < 16; ++i)
		samples[i] = std::sin(double(i));
	using Grid = ceres::Grid2D<double, 1>;
	Grid grid{samples.data(), 0, 4, 0, 4};
	ceres::BiCubicInterpolator<Grid> reference(grid);
	const auto view = almond::math::TensorView<double, 2>::make(std::span{samples}, {4, 4}, {4, 1}).value();
	Axis<double> axis{nodes, Kernel::cubic, Boundary::clamp_indices};
	for (double u : {-.25, 0., .125, 1.25, 2.875, 3., 3.5})
		for (double v : {0., .375, 1.5, 2.75, 3.})
		{
			double y{}, du{}, dv{};
			reference.Evaluate(u, v, &y, &du, &dv);
			auto r = GridWeights<double, 2>::prepare({axis, axis}, {u, v}).value().apply(view);
			if (!r || std::abs(r->value - y) + std::abs(r->gradient[0] - du) + std::abs(r->gradient[1] - dv) > 1.e-12)
				return false;
		}
	// (x-1)^6. The chosen dyadic offsets have exact sixth powers in binary64.
	const Polynomial<double, 6> p{{1, -6, 15, -20, 15, -6, 1}};
	ceres::Vector reversed(7);
	for (int i = 0; i < 7; ++i)
		reversed(i) = p[6 - i];
	std::array<double, 4> maxima{};
	for (int i = -256; i <= 256; ++i)
	{
		const auto h = i * 0x1p-16, x = 1 + h, h2 = h * h, truth = h2 * h2 * h2;
		const std::array y{horner(p, x), estrin(p, x), horner<Fusion::fused>(p, x), estrin<Fusion::fused>(p, x)};
		if (y[0] != ceres::internal::EvaluatePolynomial(reversed, x))
			return false;
		for (std::size_t k = 0; k < 4; ++k)
		{
			auto error = std::abs(y[k] - truth);
			if (!(error < 5e-14))
				return false;
			maxima[k] = std::max(maxima[k], error);
		}
	}
	std::printf("max absolute error H E Hf Ef: %.8g %.8g %.8g %.8g\n", maxima[0], maxima[1], maxima[2], maxima[3]);
	// Non-palindromic coefficients make a mistaken reversal visible.
	const Polynomial<double, 2> q{{1, -2, 3}};
	reversed.resize(3);
	for (int i = 0; i < 3; ++i)
		reversed(i) = q[2 - i];
	return ceres::internal::EvaluatePolynomial(reversed, 2) == horner(q, 2.);
}
