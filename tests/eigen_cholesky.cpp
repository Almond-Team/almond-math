#include <Eigen/Cholesky>
#include <Eigen/LU>

#include "almond/math/linalg/dense_cholesky.hpp"

namespace almond::math::tests
{
	auto eigen_cholesky() -> bool
	{
		Eigen::Matrix<double, 4, 4> r;
		r << 1, 4, 0, 1, -3, 1, 2, 4, 1, 1, 1, -2, 0, 1, 2, 3;
		const Eigen::Matrix4d a = r.transpose() * r + Eigen::Matrix4d::Identity();
		Eigen::Matrix<double, 4, 3> rhs;
		rhs << 3, 5, 7, 2, 1, -1, 0, 1, -2, 1, 3, 7;
		Eigen::Matrix<double, 4, 3> result;
		const auto matrix = *MatrixView<const double>::make(std::span<const double>{a.data(), 16}, 4, 4, 1, 4);
		const auto b = *MatrixView<const double>::make(std::span<const double>{rhs.data(), 12}, 4, 3, 1, 4);
		auto x = *MatrixView<double>::make(std::span<double>{result.data(), 12}, 4, 3, 1, 4);
		const auto factor = linalg::DenseCholesky<double>::make(matrix);
		std::array<double, 12> scratch{};
		if (!factor || !factor->solve(b, x, scratch))
			return false;
		const auto reference = a.llt().solve(rhs).eval();
		return (a * result - rhs).norm() < 1e-12 && (result - reference).norm() < 1e-12 &&
		       std::abs(factor->log_determinant() - std::log(a.determinant())) < 1e-12;
	}
} // namespace almond::math::tests
