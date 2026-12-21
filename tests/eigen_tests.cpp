#include "runtime_cases.hpp"
#include "test_runner.hpp"

auto main() -> int
{
	using namespace almond::math::tests;
	return run_cases({
		{eigen_sparse_cases, "Sparse solves disagree with Eigen.\n"},
		{eigen_spectral, "Spectral decomposition checks failed.\n"},
		{eigen_smoke, "Eigen interop checks failed.\n"},
		{eigen_solve, "Small system solution disagrees with Eigen PartialPivLU.\n"},
		{eigen_principal_axes, "Principal axes disagree with Eigen JacobiSVD.\n"},
	});
}
