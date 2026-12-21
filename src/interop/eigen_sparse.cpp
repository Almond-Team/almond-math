#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>

#include "almond/math/interop/eigen_sparse.hpp"
namespace almond::math::interop
{
	namespace
	{
		using namespace linalg::sparse;
		Result<Solution> run(const Matrix& a, Input b, Options opt)
		{
			if (a.rows() != a.cols() || a.rows() != b.size() || b.empty())
				return std::unexpected(Error::size);
			if (!std::in_range<int>(a.rows()) || !std::in_range<int>(a.nnz()))
				return std::unexpected(Error::overflow);
			if (!(opt.tolerance > 0) || !(opt.rank_tolerance >= 0) ||
			    !std::isfinite(opt.tolerance + opt.rank_tolerance))
				return std::unexpected(Error::invalid);
			if (!std::ranges::all_of(b,
			                         [](double v)
			                         {
										 return std::isfinite(v);
									 }))
				return std::unexpected(Error::non_finite);
			int n = static_cast<int>(a.rows());
			Eigen::SparseMatrix<double> m(n, n);
			std::vector<Eigen::Triplet<double>> t;
			a.each(
				[&](auto i, auto j, double v)
				{
					t.emplace_back(static_cast<int>(i), static_cast<int>(j), v);
				});
			m.setFromTriplets(t.begin(), t.end());
			Eigen::Map<const Eigen::VectorXd> rhs(b.data(), n);
			Eigen::VectorXd x;
			if (opt.method == Method::cholesky)
			{
				if (!m.isApprox(Eigen::SparseMatrix<double>(m.transpose()), opt.rank_tolerance))
					return std::unexpected(Error::not_symmetric);
				Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> solver;
				solver.compute(m);
				if (solver.info() != Eigen::Success)
					return std::unexpected(Error::not_spd);
				x = solver.solve(rhs);
			}
			else if (opt.method == Method::lu)
			{
				Eigen::SparseLU<Eigen::SparseMatrix<double>> solver;
				solver.compute(m);
				if (solver.info() != Eigen::Success)
					return std::unexpected(Error::rank);
				x = solver.solve(rhs);
			}
			else
				return std::unexpected(Error::unavailable);
			if (!x.allFinite())
				return std::unexpected(Error::non_finite);
			Solution r;
			r.method = opt.method;
			r.x.assign(x.data(), x.data() + n);
			r.residual = (m * x - rhs).norm();
			double scale = m.norm() * x.norm() + rhs.norm();
			r.relative = scale != 0 ? r.residual / scale : r.residual;
			r.converged = r.relative <= opt.tolerance;
			return r;
		}
	} // namespace
	linalg::sparse::Provider eigen_sparse() noexcept
	{
		return run;
	}
} // namespace almond::math::interop
