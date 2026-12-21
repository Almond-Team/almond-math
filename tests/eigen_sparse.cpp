#include "almond/math/interop/eigen_sparse.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool eigen_sparse_cases()
	{
		using namespace linalg::sparse;
		auto check = [](Triplets t, Method method)
		{
			auto a = Matrix::assemble(2, 2, t).value();
			Vector b{2, 3};
			auto x = solve(a, b, {method}), y = solve_with(interop::eigen_sparse(), a, b, {method});
			if (!x || !y)
				return !x && !y && x.error() == y.error();
			return x->converged && y->converged && std::abs(x->x[0] - y->x[0]) < 1e-12 &&
			       std::abs(x->x[1] - y->x[1]) < 1e-12;
		};
		return check({{0, 0, 4}, {1, 0, -1}, {0, 1, -1}, {1, 1, 2}}, Method::cholesky) &&
		       check({{0, 0, 2}, {0, 1, 1}, {1, 0, 1}}, Method::cholesky) &&
		       check({{0, 1, 2}, {1, 0, 1}, {1, 1, 3}}, Method::lu) && check({{0, 0, 1}}, Method::lu);
	}
} // namespace almond::math::tests
