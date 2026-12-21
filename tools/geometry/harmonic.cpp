#include <cstdio>
#include <igl/harmonic.h>

#include "../../examples/harmonic_cage.hpp"
int main()
{
	almond::math::examples::HarmonicSquare s;
	auto c = s.prepare().value();
	const auto weights = c.weights(s.vertices).value();
	Eigen::MatrixXd x(9, 3), data = Eigen::MatrixXd::Zero(8, 4), w;
	Eigen::MatrixXi f(8, 3);
	Eigen::VectorXi boundary(8);
	for (int i = 0; i < 9; ++i)
		for (int j = 0; j < 3; ++j)
			x(i, j) = s.vertices[i][j];
	for (int i = 0; i < 8; ++i)
	{
		boundary[i] = i;
		for (int j = 0; j < 3; ++j)
			f(i, j) = static_cast<int>(s.faces[i][j]);
		if (i < 4)
			data(i, i) = 1;
		else
			data(i, i - 4) = data(i, (i - 3) % 4) = .5;
	}
	if (!igl::harmonic(x, f, boundary, data, 1, w))
		return 1;
	double error = 0;
	for (int i = 0; i < 9; ++i)
		for (int j = 0; j < 4; ++j)
			error = std::max(error, std::abs(weights.rows[i][j] - w(i, j)));
	std::printf("libigl harmonic max_abs=%.12g residual=%.12g\n", error, weights.residual);
	return !(error <= 1e-11);
}
