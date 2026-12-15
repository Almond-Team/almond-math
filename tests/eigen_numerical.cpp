#include <Eigen/LU>
#include <Eigen/SVD>
#include <cmath>

#include "almond/math/interop/eigen.hpp"
#include "almond/math/linalg/covariance.hpp"
#include "almond/math/linalg/solve.hpp"
#include "runtime_cases.hpp"

auto almond::math::tests::eigen_solve() -> bool
{
	namespace la = linalg;
	struct ForeignBasis;
	using Map = la::LinearMap<VectorSpace<3, ForeignBasis>, VectorSpace<3>, double>;
	Eigen::Matrix3d matrix;
	matrix << 0.0, 2.0, 1.0, 3.0, 0.0, 0.0, 1.0, 1.0, 4.0;
	const Eigen::Vector3d rhs{7.0, 3.0, 15.0};
	const auto result =
		la::try_solve(interop::from_eigen<Map>(matrix), interop::from_eigen<la::Vec3<double>>(rhs), 0.01);
	const Eigen::Vector3d expected = matrix.partialPivLu().solve(rhs);
	return result && (interop::to_eigen(*result) - expected).norm() <= 1e-12;
}

auto almond::math::tests::eigen_principal_axes() -> bool
{
	Eigen::Matrix3d factor;
	factor << -6.0, 0.0, 0.0, 2.25, 1e-8, 0.0, 0.0, -0.5e-8, 0.0;
	using Map = linalg::LinearMap<VectorSpace<3>, VectorSpace<3>, double>;
	const auto axes = linalg::principal_axes(interop::from_eigen<Map>(factor));
	const Eigen::JacobiSVD<Eigen::Matrix3d> reference(factor);
	return axes && std::abs(reference.singularValues().y() - axes->lengths.at({1})) <= 5e-20;
}
