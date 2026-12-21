#include "almond/math/linalg/dense_cholesky.hpp"
#include "cases/numerical_cost.hpp"

namespace almond::math::tests
{
	auto dense_cholesky() -> bool
	{
		using Factor = linalg::DenseCholesky<double>;
		constexpr std::array a{4., 2., 2., 5.}, expected{.3125, -.125, -.125, .25};
		linalg::Mat2<double> fixed{}, identity{};
		for (std::size_t i = 0; i < 2; ++i)
			for (std::size_t j = 0; j < 2; ++j)
			{
				fixed(i, j) = a[i * 2 + j];
				identity(i, j) = i == j ? 1. : 0.;
			}
		const auto chol = linalg::cholesky(fixed);
		if (!chol || std::abs(chol->log_determinant() - std::log(16.)) > 1e-14)
			return false;
		const auto reference = chol->solve(identity);
		if (!reference)
			return false;
		numerical::Counts counts{};
		numerical::Workspace memory{counts};
		const auto prepared = Factor::make(*MatrixView<const double>::make(std::span{a}, 2, 2, 2, 1), 0, memory);
		// Checked MSVC iterators may allocate proxy objects while the PMR vector is constructed and moved.
		const auto after_prepare = counts;
		if (!prepared || prepared->size() != 2 || prepared->lower()(1, 0) != 1 || !counts.allocations ||
		    counts.live < Factor::workspace(2, 2)->bytes || Factor::workspace(~std::size_t{}, 2) ||
		    prepared->log_determinant() != chol->log_determinant())
			return false;
		std::array<double, 8> values{1, 88, 0, 88, 0, 88, 1, 88};
		std::array<double, 4> scratch{};
		const auto b = *MatrixView<const double>::make(std::span{std::as_const(values)}, 2, 2, 4, 2);
		auto x = *MatrixView<double>::make(std::span{values}.subspan(1), 2, 2, 4, 2);
		if (prepared->solve(b, x, std::span{scratch}.first<3>()) || prepared->solve(b, x, values) || x(0, 0) != 88)
			return false;
		for (int i = 0; i < 16; ++i)
			if (!prepared->solve(b, x, scratch))
				return false;
		for (std::size_t j = 0; j < 2; ++j)
		{
			const auto one =
				*MatrixView<const double>::make(std::span{std::as_const(values)}.subspan(2 * j), 2, 1, 4, 1);
			std::array<double, 2> column{};
			auto out = *MatrixView<double>::make(std::span{column}, 2, 1, 1, 1);
			const auto same = *MatrixView<const double>::make(std::span{std::as_const(column)}, 2, 1, 1, 1);
			if (!prepared->solve(one, out, scratch, linalg::TriangularSolve::lower) ||
			    !prepared->solve(same, out, scratch, linalg::TriangularSolve::transposed_lower))
				return false;
			for (std::size_t i = 0; i < 2; ++i)
				if (x(i, j) != expected[2 * i + j] || column[i] != x(i, j) || (*reference)(i, j) != x(i, j) ||
				    a[i * 2] * x(0, j) + a[i * 2 + 1] * x(1, j) != b(i, j))
					return false;
		}
		values[6] = std::numeric_limits<double>::quiet_NaN();
		values[1] = 99;
		if (prepared->solve(b, x, scratch) != std::unexpected(NumericError::non_finite) || values[1] != 99)
			return false;
		const auto make = [](const auto& data)
		{
			return Factor::make(*MatrixView<const double>::make(std::span{data}, 2, 2, 2, 1));
		};
		return counts.allocations == after_prepare.allocations && counts.live == after_prepare.live &&
		       make(std::array{1., 2., 2., 4.}) == std::unexpected(NumericError::degenerate) &&
		       make(std::array{1., 2., 0., 4.}) == std::unexpected(NumericError::invalid_argument) &&
		       make(std::array{1., 0., 0., values[6]}) == std::unexpected(NumericError::non_finite);
	}
} // namespace almond::math::tests
