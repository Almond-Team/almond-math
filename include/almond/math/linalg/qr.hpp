#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <expected>
#include <numeric>

#include "almond/math/core/numeric_error.hpp"
#include "almond/math/linalg/matrix_ops.hpp"

namespace almond::math::linalg
{
	enum class QRSize
	{
		thin,
		full
	};
	enum class Pivoting
	{
		none,
		columns
	};

	/// A[:,permutation] = Q R. Columns of Q are orthonormal, including the completion at deficient rank.
	template <CoordinateSpace From, CoordinateSpace To, detail::SupportedCoefficient T, QRSize Size>
	struct QR
	{
		static constexpr auto rows = space_traits<To>::dimension;
		static constexpr auto columns = space_traits<From>::dimension;
		static constexpr auto inner = Size == QRSize::thin ? std::min(rows, columns) : rows;
		struct Basis;
		using Intermediate = VectorSpace<inner, Basis>;
		LinearMap<Intermediate, To, T> q;
		LinearMap<From, Intermediate, T> r;
		Index<columns> permutation{};
		Pivoting pivoting{};
	};

	namespace factorization
	{
		template <typename V, typename T>
		[[nodiscard]] auto finite(const Element<V, T>& a) noexcept -> bool
		{
			return std::ranges::all_of(std::span{a.coefficients().data(), space_traits<V>::dimension},
			                           [](T x)
			                           {
										   return std::isfinite(x);
									   });
		}

		template <typename From, typename To, typename T>
		auto tail_norm(const LinearMap<From, To, T>& a, std::size_t row, std::size_t column) noexcept -> T
		{
			T norm{};
			for (auto i = row; i < space_traits<To>::dimension; ++i)
				norm = std::hypot(norm, a(i, column));
			return norm;
		}
	} // namespace factorization

	/// Small real matrices. Recompute pivot norms to avoid downdating a nearly cancelled column.
	template <QRSize Size = QRSize::thin, CoordinateSpace From, CoordinateSpace To, detail::SupportedCoefficient T>
	[[nodiscard]] auto qr(LinearMap<From, To, T> a, Pivoting pivoting = Pivoting::columns) noexcept
		-> std::expected<QR<From, To, T, Size>, NumericError>
	{
		using Factors = QR<From, To, T, Size>;
		constexpr auto m = Factors::rows;
		constexpr auto n = Factors::columns;
		if (!factorization::finite(a))
			return std::unexpected(NumericError::non_finite);
		Factors result;
		result.pivoting = pivoting;
		std::iota(result.permutation.begin(), result.permutation.end(), std::size_t{});
		auto q = identity<To, T>();
		for (std::size_t k = 0; k < std::min(m, n); ++k)
		{
			auto pivot = k;
			T norm = factorization::tail_norm(a, k, k);
			if (pivoting == Pivoting::columns)
			{
				for (auto j = k + 1; j < n; ++j)
				{
					const auto candidate = factorization::tail_norm(a, k, j);
					if (candidate > norm)
					{
						norm = candidate;
						pivot = j;
					}
				}
			}
			if (!std::isfinite(norm))
				return std::unexpected(NumericError::out_of_range);
			if (norm == 0)
				continue;
			if (pivot != k)
			{
				for (std::size_t i = 0; i < m; ++i)
					std::swap(a(i, k), a(i, pivot));
				std::swap(result.permutation.at(k), result.permutation.at(pivot));
			}
			const T sign = std::copysign(T{1}, a(k, k));
			std::array<T, m> v{};
			// Normalize before adding the signed leading component. v^T v = 2(1 + |x0|/norm).
			for (auto i = k; i < m; ++i)
				v.at(i) = a(i, k) / norm;
			const T divisor = T{1} + std::abs(v.at(k));
			v.at(k) += sign;
			a(k, k) = -sign * norm;
			for (auto i = k + 1; i < m; ++i)
				a(i, k) = 0;
			auto reflect = [&](auto entry)
			{
				T dot{};
				for (auto i = k; i < m; ++i)
					dot += v.at(i) * entry(i);
				const T weight = dot / divisor;
				for (auto i = k; i < m; ++i)
					entry(i) -= weight * v.at(i);
			};
			for (auto j = k + 1; j < n; ++j)
				reflect(
					[&](auto i) -> T&
					{
						return a(i, j);
					});
			for (std::size_t i = 0; i < m; ++i)
				reflect(
					[&](auto j) -> T&
					{
						return q(i, j);
					});
		}
		if (!factorization::finite(a) || !factorization::finite(q))
			return std::unexpected(NumericError::out_of_range);
		for (std::size_t k = 0; k < Factors::inner; ++k)
		{
			for (std::size_t i = 0; i < m; ++i)
				result.q(i, k) = q(i, k);
			for (std::size_t j = 0; j < n; ++j)
				result.r(k, j) = a(k, j);
		}
		return result;
	}
} // namespace almond::math::linalg
