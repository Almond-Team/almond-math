#pragma once

#include <limits>

#include "almond/math/linalg/qr.hpp"

namespace almond::math::linalg
{
	enum class RankMethod
	{
		pivoted_qr,
		singular_values,
		symmetric_eigenvalues
	};

	template <detail::SupportedCoefficient T>
	struct RankTolerance
	{
		T absolute{};
		T relative = T{32} * std::numeric_limits<T>::epsilon();
	};
	template <detail::SupportedCoefficient T>
	struct RankEstimate
	{
		RankMethod method;
		std::size_t count;
		T threshold;
		T scale;
	};

	namespace factorization
	{
		template <detail::SupportedCoefficient T, typename Diagonal>
		[[nodiscard]] auto classify(RankMethod method, std::size_t size, RankTolerance<T> tolerance,
		                            Diagonal diagonal) noexcept -> std::expected<RankEstimate<T>, NumericError>
		{
			if (!std::isfinite(tolerance.absolute) || !std::isfinite(tolerance.relative) || tolerance.absolute < 0 ||
			    tolerance.relative < 0)
				return std::unexpected(NumericError::invalid_argument);
			T scale{};
			for (std::size_t i = 0; i < size; ++i)
			{
				if (!std::isfinite(diagonal(i)))
					return std::unexpected(NumericError::non_finite);
				scale = std::max(scale, std::abs(diagonal(i)));
			}
			const auto threshold = std::max(tolerance.absolute, scale * tolerance.relative);
			if (!std::isfinite(threshold))
				return std::unexpected(NumericError::out_of_range);
			std::size_t count = 0;
			for (std::size_t i = 0; i < size; ++i)
				if (std::abs(diagonal(i)) > threshold)
					++count;
			return RankEstimate<T>{method, count, threshold, scale};
		}
	} // namespace factorization

	template <typename From, typename To, typename T, QRSize Size>
	[[nodiscard]] auto numerical_rank(const QR<From, To, T, Size>& f, RankTolerance<T> tolerance = {}) noexcept
		-> std::expected<RankEstimate<T>, NumericError>
	{
		constexpr auto count = std::min(space_traits<To>::dimension, space_traits<From>::dimension);
		// Without pivoting, an off-diagonal entry may carry the entire rank.
		if (f.pivoting == Pivoting::none)
		{
			const auto pivoted = qr(f.r);
			if (!pivoted)
				return std::unexpected(pivoted.error());
			return factorization::classify(RankMethod::pivoted_qr, count, tolerance,
			                               [&](auto i)
			                               {
											   return pivoted->r(i, i);
										   });
		}
		return factorization::classify(RankMethod::pivoted_qr, count, tolerance,
		                               [&](auto i)
		                               {
										   return f.r(i, i);
									   });
	}

	template <typename From, typename To, typename T, QRSize Size, typename RHS>
	requires(space_traits<To>::dimension >= space_traits<From>::dimension)
	[[nodiscard]] auto least_squares(const QR<From, To, T, Size>& f, const LinearMap<RHS, To, T>& b,
	                                 RankTolerance<T> tolerance = {}) noexcept
		-> std::expected<LinearMap<RHS, From, T>, NumericError>
	{
		if (!factorization::finite(b))
			return std::unexpected(NumericError::non_finite);
		const auto rank = numerical_rank(f, tolerance);
		if (!rank)
			return std::unexpected(rank.error());
		if (rank->count != f.columns)
			return std::unexpected(NumericError::singular);
		auto rhs = compose(transpose(f.q), b);
		LinearMap<RHS, From, T> result;
		for (std::size_t c = 0; c < space_traits<RHS>::dimension; ++c)
		{
			for (auto end = f.columns; end != 0; --end)
			{
				const auto i = end - 1;
				T value = rhs(i, c);
				for (auto j = i + 1; j < f.columns; ++j)
					value -= f.r(i, j) * rhs(j, c);
				rhs(i, c) = value / f.r(i, i);
				result(f.permutation.at(i), c) = rhs(i, c);
			}
		}
		if (!factorization::finite(result))
			return std::unexpected(NumericError::out_of_range);
		return result;
	}

	template <typename From, typename To, typename T, QRSize Size>
	requires(space_traits<To>::dimension >= space_traits<From>::dimension)
	[[nodiscard]] auto least_squares(const QR<From, To, T, Size>& f, const Element<To, T>& b,
	                                 RankTolerance<T> tolerance = {}) noexcept
		-> std::expected<Element<From, T>, NumericError>
	{
		LinearMap<ScalarSpace<>, To, T> rhs;
		set_column(rhs, 0, b);
		auto solution = least_squares(f, rhs, tolerance);
		if (!solution)
			return std::unexpected(solution.error());
		return column(*solution, 0);
	}
} // namespace almond::math::linalg
