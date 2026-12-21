#pragma once
#include "almond/math/linalg/sparse/solve.hpp"
namespace almond::math::interop
{
	linalg::sparse::Provider eigen_sparse() noexcept;
}
