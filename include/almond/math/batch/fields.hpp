#pragma once
#include "almond/math/batch/detail/channels.hpp"
#include "almond/math/gp/kernels.hpp"

namespace almond::math::batch
{
	/// Columns are independent fields. Rows are modes on input and sample sites on output.
	/// Both strides are in doubles. No temporary workspace or overlap is permitted.
	[[nodiscard]] inline auto synthesize(const gp::Features& basis, std::uint64_t revision,
	                                     MatrixView<const double> coefficients, MatrixView<double> samples) noexcept
		-> std::expected<void, NumericError>
	{
		if (basis.revision() != revision)
			return std::unexpected(NumericError::invalid_argument);
		double bound = 0;
		for (std::size_t i = 0; i < basis.size(); ++i)
		{
			double sum = 0;
			for (double value : basis.row(i))
				sum += std::abs(value);
			bound = std::max(bound, sum);
		}
		if (!std::isfinite(bound))
			return std::unexpected(NumericError::out_of_range);
		auto valid = channel_detail::validate(coefficients, samples, basis.modes(), basis.size(), bound);
		if (!valid || coefficients.columns() == 0)
			return valid;
		for (std::size_t i = 0; i < basis.size(); ++i)
		{
			const auto row = basis.row(i);
			for (std::size_t k = 0; k < row.size(); ++k)
				channel_detail::add(coefficients, samples, k, i, row[k], k == 0);
			for (std::size_t j = 0; j < samples.columns(); ++j)
				if (!std::isfinite(samples(i, j)))
					return std::unexpected(NumericError::out_of_range);
		}
		return {};
	}
} // namespace almond::math::batch
