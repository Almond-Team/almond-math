#include <Eigen/Core>
#include <iostream>
#include <smooth/se3.hpp>
#include <sophus/se3.hpp>
#include <sstream>

#include "almond/math/lie/small_jacobian.hpp"
#include "ceres_jacobian.hpp"
int main()
{
	using namespace almond::math;
	using namespace almond::math::lie;
	using F = Motion<3>;
	Tangent<F, double> x;
	Eigen::Matrix<double, 6, 1> other;
	for (int i = 0; i < 6; ++i)
		other[(i + 3) % 6] = x[i] = 0.1 * (i + 1);
	auto g = lie::exp(x);
	auto jl = SmallJacobian<F, double>::make(x, Side::left), jr = SmallJacobian<F, double>::make(x, Side::right);
	if (!g || !jl || !jr)
		return 1;
	auto matrix_error = [&](auto m)
	{
		double worst{};
		for (int i = 0; i < 4; ++i)
			for (int j = 0; j < 4; ++j)
				worst = std::max(worst, std::abs(m(i, j) - g->matrix()(i, j)));
		return worst;
	};
	auto jacobian_error = [](const auto& m, const auto& reference)
	{
		double worst{};
		for (int i = 0; i < 6; ++i)
			for (int j = 0; j < 6; ++j)
				worst = std::max(worst, std::abs(m(i, j) - reference((i + 3) % 6, (j + 3) % 6)));
		return worst;
	};
	auto sophus = std::max(matrix_error(Sophus::SE3d::exp(other).matrix()),
	                       jacobian_error(jl->matrix(), Sophus::SE3d::leftJacobian(other)));
	auto smooth_error = std::max(matrix_error(smooth::SE3d::exp(other).matrix()),
	                             jacobian_error(jr->matrix(), smooth::SE3d::dr_exp(other)));
	auto q = *linalg::UnitQuat<double>::from_quat({1, 2, -3, 4});
	double ceres_error{};
	Eigen::Matrix<double, 4, 3, Eigen::RowMajor> derivative;
	ceres::QuaternionPlusJacobianImpl<ceres::CeresQuaternionOrder>(q.raw().coefficients().coefficients().data(),
	                                                               derivative.data());
	const Spin<3, double> base{spin::Spin3<double>{q}};
	for (std::size_t j = 0; j < 3; ++j)
	{
		auto v = *Tangent<Cover<3>, double>::basis(j) * 1.e-5;
		auto a = lie::plus<Side::left>(base, v), b = lie::plus<Side::left>(base, -v);
		for (std::size_t i = 0; i < 4; ++i)
		{
			auto diff =
				(a->representative().raw().coefficients()[i] - b->representative().raw().coefficients()[i]) / 2.e-5;
			ceres_error =
				std::max(ceres_error,
				         std::abs(diff - derivative(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) / 2));
		}
	}
	std::cout << "Sophus " << sophus << " smooth " << smooth_error << " Ceres " << ceres_error << '\n';
	return sophus < 1e-12 && smooth_error < 1e-12 && ceres_error < 1e-9 ? 0 : 1;
}
