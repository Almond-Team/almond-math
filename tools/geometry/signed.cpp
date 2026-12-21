#include <Eigen/Eigenvalues>
#include <cstdio>

#include "../../tests/cases/refine.hpp"
#include "almond/math/discrete/spin_transform.hpp"
using namespace almond::math;
using namespace almond::math::discrete;
Eigen::MatrixXd dense(const sp::Matrix& a)
{
	Eigen::MatrixXd x = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(a.rows()), static_cast<Eigen::Index>(a.cols()));
	a.each(
		[&](Id i, Id j, double v)
		{
			x(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = v;
		});
	return x;
}
int main()
{
	tests::cases::Mesh input(tests::cases::refine(tests::cases::sphere()));
	auto& c = input.c;
	auto op = SurfaceDirac::prepare(c, *Metric::from_positions(c, input.x), input.x).value();
	auto p = SpinPencil::prepare(c, op, sp::Vector(c.count(2))).value();
	auto modes = signed_spectrum(p).value();
	auto d = dense(op.d), b = dense(op.b), m = dense(op.face_mass);
	Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> h(d.transpose() * m * d);
	if (h.info() != Eigen::Success)
		return 1;
	auto rank = (h.eigenvalues().array() > 1e-10).count();
	Eigen::MatrixXd u =
		h.eigenvectors().rightCols(rank) * h.eigenvalues().tail(rank).array().sqrt().inverse().matrix().asDiagonal();
	Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> s(u.transpose() * b.transpose() * m * d * u);
	if (s.info() != Eigen::Success)
		return 2;
	auto nu = s.eigenvalues();
	auto infinite = (nu.array().abs() < 1e-10).count();
	if (modes.common_kernel != Id(d.cols() - rank) || modes.infinite != Id(infinite) || modes.modes.size() != 8)
		return 3;
	double error = 0, residual = 0;
	for (Id i = 0; i < 8; ++i)
	{
		auto& f = modes.modes[i];
		double expected = 1 / nu[static_cast<Eigen::Index>(i < 4 ? i : Id(rank) - 1 - (i - 4))];
		error = std::max(error, std::abs(f.gamma - expected));
		auto x = pack(f.field);
		Eigen::VectorXd y = m * d * Eigen::Map<Eigen::VectorXd>(x.data(), static_cast<Eigen::Index>(x.size()));
		residual = std::max(residual, ((d - f.gamma * b).transpose() * y).norm() / (d.transpose() * y).norm());
	}
	std::printf("kernel=%zu infinite=%zu gamma=(%g,%g) max abs=%g residual=%g\n", modes.common_kernel, modes.infinite,
	            modes.modes[0].gamma, modes.modes[4].gamma, error, residual);
	return error > 1e-10 || residual > 1e-10;
}
