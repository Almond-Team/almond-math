#pragma once
#include <numbers>

#include "almond/math/probability/gaussian_conditioning.hpp"

namespace almond::math::gs
{
	template <size_t Bands = 10, std::floating_point T>
	auto temporal_encoding(T seconds, T frequency_scale = T(1)) -> std::expected<std::array<T, 2 * Bands>, NumericError>
	{
		T phase = seconds * frequency_scale * std::numbers::pi_v<T>;
		std::array<T, 2 * Bands> result;
		for (size_t i = 0; i < Bands; i++, phase *= 2)
		{
			if (!std::isfinite(phase))
				return std::unexpected(NumericError::out_of_range);
			result[2 * i] = std::sin(phase);
			result[2 * i + 1] = std::cos(phase);
		}
		return result;
	}
	enum class DiagonalUpdate
	{
		logarithmic,
		additive
	};
	template <CoordinateSpace Joint, typename T>
	struct Refinement
	{
		static constexpr size_t n = space_traits<Joint>::dimension;
		Element<Joint, T> mean_delta{};
		// Lower triangle, row-major, in the declared joint order.
		std::array<T, n*(n + 1) / 2> lower_delta{};
		DiagonalUpdate diagonal = DiagonalUpdate::logarithmic;
	};
	template <class X, class U, class T>
	auto refine(const probability::GaussianBlocks<X, U, T>& input, const Refinement<DirectSum<X, U>, T>& residual)
		-> std::expected<probability::GaussianBlocks<X, U, T>, NumericError>
	{
		using Blocks = probability::GaussianBlocks<X, U, T>;
		auto original = linalg::cholesky(input.covariance());
		if (!original)
			return std::unexpected(original.error());
		if (residual.diagonal != DiagonalUpdate::logarithmic && residual.diagonal != DiagonalUpdate::additive)
			return std::unexpected(NumericError::invalid_argument);
		auto mean = input.mean() + residual.mean_delta;
		auto& l = original->lower;
		size_t k = 0;
		for (size_t i = 0; i < residual.n; ++i)
			for (size_t j = 0; j <= i; ++j)
			{
				auto d = residual.lower_delta[k++];
				if (!std::isfinite(d))
					return std::unexpected(NumericError::non_finite);
				if (i == j && residual.diagonal == DiagonalUpdate::logarithmic)
					l(i, j) *= std::exp(d);
				else
					l(i, j) += d;
				if (!std::isfinite(l(i, j)) || (i == j && l(i, j) <= 0))
					return std::unexpected(NumericError::out_of_range);
			}
		auto covariance = linalg::compose(l, linalg::transpose(l));
		auto validated = linalg::cholesky(covariance);
		if (!validated)
			return std::unexpected(validated.error());
		return Blocks::from_joint(mean, covariance);
	}
} // namespace almond::math::gs
