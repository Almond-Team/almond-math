#include "matrix_action.hpp"

namespace almond::math::benchmarks
{
	auto MatrixAction::evaluate() const noexcept -> linalg::Vec2<double>
	{
		return linalg::apply(matrix, vector);
	}
} // namespace almond::math::benchmarks
