#pragma once

#include "almond/math/linalg/symmetric_eigen.hpp"

namespace almond::math::linalg
{
	/// Columns correspond to descending eigenvalues. Only the leading rank.count columns are active.
	template <CoordinateSpace V, std::floating_point T>
	struct PsdFactor
	{
		using Latent = typename SymmetricEigen<V, T>::Coordinates;
		LinearMap<Latent, V, T> columns{};
		RankEstimate<T> rank{};
	};

	template <CoordinateSpace V, std::floating_point T>
	[[nodiscard]] auto psd_factor(const LinearMap<V, V, T>& covariance, RankTolerance<T> tolerance = {}) noexcept
		-> std::expected<PsdFactor<V, T>, NumericError>
	{
		const auto spectrum = symmetric_eigen(covariance);
		if (!spectrum)
			return std::unexpected(spectrum.error());
		const auto signature = spectrum->inertia(tolerance);
		if (!signature)
			return std::unexpected(signature.error());
		if (signature->negative)
			return std::unexpected(NumericError::degenerate);
		PsdFactor<V, T> result{};
		result.rank = signature->rank;
		for (std::size_t j = 0; j < result.rank.count; ++j)
		{
			const auto scale = std::sqrt(spectrum->values.at(j));
			for (std::size_t i = 0; i < space_traits<V>::dimension; ++i)
				result.columns(i, j) = scale * spectrum->vectors(i, j);
		}
		return result;
	}
} // namespace almond::math::linalg
