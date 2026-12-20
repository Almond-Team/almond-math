#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "almond/math/linalg/least_squares.hpp"

namespace almond::math::linalg
{
	template <detail::SupportedCoefficient T>
	struct Inertia
	{
		std::size_t positive{}, negative{}, zero{};
		RankEstimate<T> rank{};
	};

	template <CoordinateSpace V, detail::SupportedCoefficient T>
	struct SymmetricEigen
	{
		static constexpr auto n = space_traits<V>::dimension;
		struct Eigenbasis;
		using Coordinates = VectorSpace<n, Eigenbasis>;
		/// Descending eigenvalues and corresponding orthonormal columns.
		std::array<T, n> values{};
		LinearMap<Coordinates, V, T> vectors;
		std::size_t sweeps{};
		T largest_off_diagonal{};

		[[nodiscard]] auto inertia(RankTolerance<T> tolerance = {}) const noexcept
			-> std::expected<Inertia<T>, NumericError>
		{
			const auto rank = factorization::classify(RankMethod::symmetric_eigenvalues, n, tolerance,
			                                          [&](auto i)
			                                          {
														  return values.at(i);
													  });
			if (!rank)
				return std::unexpected(rank.error());
			Inertia<T> result;
			result.rank = *rank;
			for (const auto x : values)
			{
				if (x > rank->threshold)
					++result.positive;
				else if (x < -rank->threshold)
					++result.negative;
				else
					++result.zero;
			}
			return result;
		}
	};

	namespace factorization
	{
		template <typename V, typename T>
		void jacobi_plane(LinearMap<V, V, T>& a, SymmetricEigen<V, T>& eigen, std::size_t p, std::size_t q) noexcept
		{
			const auto off = a(p, q);
			const auto delta = (a(q, q) - a(p, p)) / 2;
			const auto t = off / std::copysign(std::abs(delta) + std::hypot(delta, off), delta);
			const auto c = T{1} / std::hypot(T{1}, t);
			const auto s = t * c;
			auto rotate = [&](T& x, T& y)
			{
				const T initial = x;
				x = c * initial - s * y;
				y = s * initial + c * y;
			};
			a(p, p) -= t * off;
			a(q, q) += t * off;
			a(p, q) = a(q, p) = 0;
			for (std::size_t i = 0; i < eigen.n; ++i)
			{
				if (i != p && i != q)
				{
					rotate(a(i, p), a(i, q));
					a(p, i) = a(i, p);
					a(q, i) = a(i, q);
				}
				rotate(eigen.vectors(i, p), eigen.vectors(i, q));
			}
		}
	} // namespace factorization

	/// Cyclic Jacobi iteration on a scaled symmetric matrix. The rank tolerance is independent of convergence.
	template <CoordinateSpace V, detail::SupportedCoefficient T>
	[[nodiscard]] auto symmetric_eigen(LinearMap<V, V, T> a, std::size_t max_sweeps = 48) noexcept
		-> std::expected<SymmetricEigen<V, T>, NumericError>
	{
		constexpr auto n = space_traits<V>::dimension;
		if (!factorization::finite(a))
			return std::unexpected(NumericError::non_finite);
		SymmetricEigen<V, T> result;
		T scale{};
		for (std::size_t i = 0; i < n; ++i)
		{
			result.vectors(i, i) = 1;
			for (std::size_t j = 0; j <= i; ++j)
			{
				if (a(i, j) != a(j, i))
					return std::unexpected(NumericError::invalid_argument);
				scale = std::max(scale, std::abs(a(i, j)));
			}
		}
		if (scale == 0)
			return result;
		a = a / scale;
		constexpr T tolerance = T{4} * std::numeric_limits<T>::epsilon();
		for (;;)
		{
			T largest{};
			for (std::size_t p = 0; p < n; ++p)
				for (auto q = p + 1; q < n; ++q)
					largest = std::max(largest, std::abs(a(p, q)));
			if (largest <= tolerance)
			{
				result.largest_off_diagonal = largest * scale;
				break;
			}
			if (result.sweeps == max_sweeps)
				return std::unexpected(NumericError::no_convergence);
			for (std::size_t p = 0; p < n; ++p)
				for (auto q = p + 1; q < n; ++q)
					if (std::abs(a(p, q)) > tolerance)
						factorization::jacobi_plane(a, result, p, q);
			++result.sweeps;
		}
		for (std::size_t i = 0; i < n; ++i)
		{
			result.values.at(i) = a(i, i) * scale;
			if (!std::isfinite(result.values.at(i)))
				return std::unexpected(NumericError::out_of_range);
			for (auto j = i; j > 0 && result.values.at(j) > result.values.at(j - 1); --j)
			{
				std::swap(result.values.at(j), result.values.at(j - 1));
				for (std::size_t k = 0; k < n; ++k)
					std::swap(result.vectors(k, j), result.vectors(k, j - 1));
			}
		}
		return result;
	}
} // namespace almond::math::linalg
