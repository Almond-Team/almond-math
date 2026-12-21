#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <expected>
#include <limits>

#include "almond/math/linalg/matrix.hpp"
#include "almond/math/linalg/vector_ops.hpp"

namespace almond::math::statistics
{
	enum class Normalization
	{
		population,
		frequency,
		reliability
	};

	/// Mergeable weighted Welford accumulator. Coordinates are relative to the first positive-weight observation.
	template <std::size_t N = 1>
	class Moments
	{
	public:
		using Point = linalg::Vec<double, N>;
		using Matrix = linalg::Mat<N, N, double>;

		[[nodiscard]] auto count() const noexcept -> std::uint64_t
		{
			return count_;
		}
		[[nodiscard]] auto weight() const noexcept -> double
		{
			return weight_;
		}
		[[nodiscard]] auto squared_weights() const noexcept -> double
		{
			return squares_;
		}
		[[nodiscard]] auto central_sum() const noexcept -> const Matrix&
		{
			return sum_;
		}
		[[nodiscard]] auto mean() const noexcept -> std::expected<Point, NumericError>
		{
			if (!count_)
				return std::unexpected(NumericError::zero_weight);
			return origin_ + offset_;
		}
		[[nodiscard]] auto add(double value, double weight = 1.) noexcept -> std::expected<void, NumericError>
		requires(N == 1)
		{
			return add(linalg::make_vec(value), weight);
		}
		[[nodiscard]] auto add(Point point, double weight = 1.) noexcept -> std::expected<void, NumericError>
		{
			if (!detail::finite(point) || !std::isfinite(weight))
				return std::unexpected(NumericError::non_finite);
			if (weight < 0)
				return std::unexpected(NumericError::invalid_argument);
			if (weight == 0)
				return {};
			Moments one;
			one.count_ = 1;
			one.weight_ = weight;
			one.squares_ = weight * weight;
			if (!std::isfinite(one.squares_) || one.squares_ == 0)
				return std::unexpected(NumericError::out_of_range);
			one.integral_ = std::trunc(weight) == weight;
			one.origin_ = point;
			return merge(one);
		}
		[[nodiscard]] auto merge(const Moments& rhs) noexcept -> std::expected<void, NumericError>
		{
			if (!rhs.count_)
				return {};
			if (!count_)
			{
				*this = rhs;
				return {};
			}
			if (rhs.count_ > std::numeric_limits<std::uint64_t>::max() - count_)
				return std::unexpected(NumericError::out_of_range);
			const auto weight = weight_ + rhs.weight_;
			const auto squares = squares_ + rhs.squares_;
			if (!std::isfinite(squares) || !std::isfinite(weight))
				return std::unexpected(NumericError::out_of_range);
			const auto delta = (rhs.origin_ - origin_) + (rhs.offset_ - offset_);
			const auto offset = offset_ + scale(delta, rhs.weight_ / weight);
			if (!detail::finite(offset) || !detail::finite(origin_ + offset))
				return std::unexpected(NumericError::out_of_range);
			auto sum = sum_;
			const auto correction = weight_ * (rhs.weight_ / weight);
			for (std::size_t i = 0; i < N; ++i)
				for (std::size_t j = 0; j <= i; ++j)
				{
					const auto value = sum_(i, j) + rhs.sum_(i, j) + correction * delta[i] * delta[j];
					if (!std::isfinite(value))
						return std::unexpected(NumericError::out_of_range);
					sum(i, j) = sum(j, i) = value;
				}
			sum_ = sum;
			offset_ = offset;
			weight_ = weight;
			squares_ = squares;
			integral_ &= rhs.integral_;
			count_ += rhs.count_;
			return {};
		}
		[[nodiscard]] auto covariance(Normalization mode) const noexcept -> std::expected<Matrix, NumericError>
		{
			if (count_ == 0)
				return std::unexpected(NumericError::zero_weight);
			double divisor = weight_;
			if (mode == Normalization::frequency)
			{
				if (!integral_)
					return std::unexpected(NumericError::invalid_argument);
				divisor -= 1;
			}
			if (mode == Normalization::reliability)
			{
				if (count_ < 2)
					return std::unexpected(NumericError::degenerate);
				divisor -= squares_ / weight_;
			}
			if (!(divisor > 0))
				return std::unexpected(NumericError::degenerate);
			auto result = sum_;
			for (std::size_t i = 0; i < N; ++i)
				for (std::size_t j = 0; j < N; ++j)
				{
					result(i, j) /= divisor;
					if (!std::isfinite(result(i, j)))
						return std::unexpected(NumericError::out_of_range);
				}
			return result;
		}
		[[nodiscard]] auto variance(std::size_t axis, Normalization mode) const noexcept
			-> std::expected<double, NumericError>
		{
			if (axis >= N)
				return std::unexpected(NumericError::invalid_argument);
			const auto matrix = covariance(mode);
			if (!matrix)
				return std::unexpected(matrix.error());
			return (*matrix)(axis, axis);
		}
		[[nodiscard]] auto correlation(std::size_t i, std::size_t j) const noexcept
			-> std::expected<double, NumericError>
		{
			if (i >= N || j >= N)
				return std::unexpected(NumericError::invalid_argument);
			if (sum_(i, i) <= 0 || sum_(j, j) <= 0)
				return std::unexpected(NumericError::degenerate);
			return std::clamp(sum_(i, j) / std::sqrt(sum_(i, i)) / std::sqrt(sum_(j, j)), -1., 1.);
		}
		/// Requires independent observations, fixed weights and equal underlying variance.
		[[nodiscard]] auto independent_standard_error(std::size_t axis, Normalization mode) const noexcept
			-> std::expected<double, NumericError>
		{
			if (mode == Normalization::population)
				return std::unexpected(NumericError::invalid_argument);
			const auto s = variance(axis, mode);
			if (!s)
				return std::unexpected(s.error());
			const auto factor = mode == Normalization::frequency ? 1 / weight_ : (squares_ / weight_) / weight_;
			return std::sqrt(*s * factor);
		}

	private:
		Point origin_{}, offset_{};
		Matrix sum_{};
		std::uint64_t count_{};
		double weight_{}, squares_{};
		bool integral_ = true;
	};
} // namespace almond::math::statistics
