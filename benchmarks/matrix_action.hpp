#pragma once
#include "almond/math/linalg/matrix.hpp"
#include "almond/math/linalg/vector.hpp"
namespace almond::math::benchmarks
{
	struct MatrixAction
	{
		linalg::Mat<2, 3, double> matrix;
		linalg::Vec3<double> vector = linalg::make_vec(7., 8., 9.);
		constexpr MatrixAction() noexcept
		{
			for (std::size_t row = 0; row < 2; ++row)
				for (std::size_t col = 0; col < 3; ++col)
					matrix(row, col) = static_cast<double>(row * 3 + col + 1);
		}
		[[nodiscard]] auto evaluate() const noexcept -> linalg::Vec2<double>;
	};
} // namespace almond::math::benchmarks
