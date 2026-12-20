#pragma once

#include <algorithm>
#include <array>
#include <expected>
#include <span>

#include "almond/math/linalg/least_squares.hpp"

namespace almond::math::linalg
{
	/// Explicit provider, empty in the SDK-free profile. Buffers use packed column-major order.
	template <detail::SupportedCoefficient T>
	struct SpectralProvider
	{
		using Compute = std::expected<void, NumericError> (*)(std::size_t, std::size_t, std::span<const T>,
		                                                      std::span<T>, std::span<T>, std::span<T>);
		Compute compute{};
		[[nodiscard]] explicit constexpr operator bool() const noexcept
		{
			return compute != nullptr;
		}
	};

	enum class PolarPolicy
	{
		require_full_rank,
		partial_isometry,
		complete_orthogonal
	};

	template <typename From, typename To, typename T>
	struct RightPolar
	{
		LinearMap<From, To, T> isometry;
		LinearMap<From, From, T> positive;
		bool unique;
	};

	template <CoordinateSpace From, CoordinateSpace To, detail::SupportedCoefficient T>
	struct ThinSVD
	{
		static constexpr auto rows = space_traits<To>::dimension;
		static constexpr auto columns = space_traits<From>::dimension;
		static constexpr auto n = std::min(rows, columns);
		struct Basis;
		using Inner = VectorSpace<n, Basis>;
		LinearMap<Inner, To, T> u;
		std::array<T, n> values{};
		LinearMap<Inner, From, T> v;
		RankEstimate<T> rank{};

		[[nodiscard]] auto pseudoinverse() const noexcept -> std::expected<LinearMap<To, From, T>, NumericError>
		{
			auto scaled = v;
			for (std::size_t j = 0; j < n; ++j)
				for (std::size_t i = 0; i < columns; ++i)
					scaled(i, j) = values.at(j) > rank.threshold ? v(i, j) / values.at(j) : T{};
			auto result = compose(scaled, transpose(u));
			if (!factorization::finite(result))
				return std::unexpected(NumericError::out_of_range);
			return result;
		}

		/// The positive factor always uses all singular values. A partial isometry drops subthreshold directions.
		[[nodiscard]] auto right_polar(PolarPolicy policy) const noexcept
			-> std::expected<RightPolar<From, To, T>, NumericError>
		{
			const bool full = rank.count == n;
			if (!full && policy == PolarPolicy::require_full_rank)
				return std::unexpected(NumericError::singular);
			auto scaled = v;
			auto left = u;
			for (std::size_t j = 0; j < n; ++j)
			{
				for (std::size_t i = 0; i < columns; ++i)
					scaled(i, j) *= values.at(j);
				if (policy == PolarPolicy::partial_isometry && values.at(j) <= rank.threshold)
					for (std::size_t i = 0; i < rows; ++i)
						left(i, j) = 0;
			}
			auto positive = compose(scaled, transpose(v));
			if (!factorization::finite(positive))
				return std::unexpected(NumericError::out_of_range);
			return RightPolar<From, To, T>{compose(left, transpose(v)), positive, full};
		}

		/// Orientation correction is separate from the polar decomposition.
		[[nodiscard]] auto nearest_rotation() const noexcept -> std::expected<LinearMap<From, To, T>, NumericError>
		requires(rows == columns)
		{
			if (rank.count < n)
				return std::unexpected(NumericError::singular);
			auto rotation = compose(u, transpose(v));
			if (determinant(rotation) > 0)
				return rotation;
			auto corrected = u;
			for (std::size_t i = 0; i < rows; ++i)
				corrected(i, n - 1) = -u(i, n - 1);
			return compose(corrected, transpose(v));
		}
	};

	template <typename From, typename To, detail::SupportedCoefficient T>
	[[nodiscard]] auto svd(SpectralProvider<T> provider, const LinearMap<From, To, T>& a,
	                       RankTolerance<T> tolerance = {}) -> std::expected<ThinSVD<From, To, T>, NumericError>
	{
		if (!provider)
			return std::unexpected(NumericError::unavailable);
		if (!factorization::finite(a))
			return std::unexpected(NumericError::non_finite);
		ThinSVD<From, To, T> result;
		auto packed = [](auto& x)
		{
			return std::span{x.coefficients().data(), std::remove_cvref_t<decltype(x)>::shape_type::size};
		};
		const auto status =
			provider.compute(result.rows, result.columns, packed(a), packed(result.u), result.values, packed(result.v));
		if (!status)
			return std::unexpected(status.error());
		if (!factorization::finite(result.u) || !factorization::finite(result.v))
			return std::unexpected(NumericError::out_of_range);
		const auto rank = factorization::classify(RankMethod::singular_values, result.n, tolerance,
		                                          [&](auto i)
		                                          {
													  return result.values.at(i);
												  });
		if (!rank)
			return std::unexpected(rank.error());
		result.rank = *rank;
		return result;
	}
} // namespace almond::math::linalg
