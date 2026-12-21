#pragma once
#include "almond/math/linalg/least_squares.hpp"
#include "almond/math/polynomial/rational.hpp"

namespace almond::math::polynomial
{
	enum class PadeError
	{
		insufficient_order,
		invalid_argument,
		non_finite,
		inconsistent,
		ill_conditioned
	};
	struct PadeFailure
	{
		PadeError reason;
		std::size_t missing{};
	};
	template <detail::SupportedCoefficient T>
	struct PadeOptions
	{
		linalg::RankTolerance<T> rank{};
		T minimum_pivot_ratio = std::numeric_limits<T>::epsilon() * 64;
		T tolerance = std::numeric_limits<T>::epsilon() * 256;
	};
	template <detail::SupportedCoefficient T>
	struct Pade
	{
		RationalFunction<T> local;
		T center{};
		std::size_t rank{};
		std::optional<std::size_t> numerator_degree;
		std::size_t denominator_degree{};
		T residual{}, pivot_ratio{1};
		bool reduced{};
		[[nodiscard]] auto evaluate(T x) const
		{
			return polynomial::evaluate(local, x - center);
		}
	};
	namespace approximation
	{
		template <typename T>
		using Answer = std::expected<Pade<T>, PadeFailure>;

		// Retain all N equations even when trying a smaller denominator of degree R.
		template <std::size_t M, std::size_t N, std::size_t R, detail::SupportedCoefficient T>
		auto candidate(std::span<const T> f, T center, Domain local, PadeOptions<T> options, std::size_t rank)
			-> Answer<T>
		{
			constexpr auto failure = [](PadeError code)
			{
				return std::unexpected(PadeFailure{code});
			};
			std::array<T, R + 1> q{};
			q[0] = 1;
			T ratio = 1;
			if constexpr (R > 0)
			{
				using Columns = VectorSpace<R>;
				using Rows = VectorSpace<N>;
				linalg::LinearMap<Columns, Rows, T> a;
				Element<Rows, T> b;
				for (std::size_t i = 0; i < N; ++i)
				{
					b[i] = -f[M + i + 1];
					for (std::size_t j = 0; j < R; ++j)
						a(i, j) = j <= M + i ? f[M + i - j] : T{};
				}
				auto qr = linalg::qr(a, linalg::Pivoting::columns);
				if (!qr)
					return failure(PadeError::ill_conditioned);
				auto estimate = linalg::numerical_rank(*qr, options.rank);
				if (!estimate)
					return failure(PadeError::invalid_argument);
				if constexpr (R == N)
					rank = estimate->count;
				if (estimate->count < R)
				{
					auto lower = candidate<M, N, R - 1>(f, center, local, options, rank);
					if (!lower && lower.error().reason == PadeError::inconsistent && qr->r(R - 1, R - 1) != 0)
						return failure(PadeError::ill_conditioned);
					return lower;
				}
				ratio = std::abs(qr->r(R - 1, R - 1)) / estimate->scale;
				if (!(ratio >= options.minimum_pivot_ratio))
					return failure(PadeError::ill_conditioned);
				auto solution = linalg::least_squares(*qr, b, options.rank);
				if (!solution)
					return failure(PadeError::ill_conditioned);
				for (std::size_t i = 0; i < R; ++i)
					q[i + 1] = (*solution)[i];
			}
			// Cancel trailing degrees only after rechecking the original requested order.
			auto verify = [&](std::size_t degree) -> Answer<T>
			{
				Pade<T> result{};
				result.center = center;
				result.rank = rank;
				result.pivot_ratio = ratio;
				auto& numerator = result.local.numerator;
				auto& denominator = result.local.denominator;
				numerator.domain = denominator.domain = local;
				denominator.coefficients.assign(q.begin(), q.begin() + degree + 1);
				numerator.coefficients.resize(M + 1);
				for (std::size_t k = 0; k <= M + N; ++k)
				{
					T sum{}, scale{};
					for (std::size_t j = 0; j <= std::min(k, degree); ++j)
					{
						const T term = q[j] * f[k - j];
						sum += term;
						scale += std::abs(term);
					}
					if (!std::isfinite(sum) || !std::isfinite(scale))
						return failure(PadeError::non_finite);
					if (k <= M)
						numerator[k] = sum;
					const T error = std::abs(sum - (k <= M ? numerator[k] : T{}));
					result.residual = std::max(result.residual, error);
					if (error > options.tolerance * scale)
						return failure(PadeError::inconsistent);
				}
				result.numerator_degree = polynomial::degree(numerator);
				result.denominator_degree = *polynomial::degree(denominator);
				result.reduced = result.denominator_degree < N || result.numerator_degree.value_or(0) < M;
				return result;
			};
			auto result = verify(R);
			if (!result)
			{
				if constexpr (R == N && R > 0)
				{
					if (result.error().reason == PadeError::inconsistent)
						return failure(PadeError::ill_conditioned);
				}
				return result;
			}
			for (auto j = R; j > 0; --j)
			{
				if (std::abs(q[j]) > options.tolerance)
					break;
				auto simpler = verify(j - 1);
				if (!simpler)
					break;
				result = std::move(simpler);
			}
			return result;
		}
	} // namespace approximation

	/// Normalized Taylor coefficients at center, in ascending powers of x-center.
	template <std::size_t M, std::size_t N, detail::SupportedCoefficient T>
	requires(M < std::numeric_limits<std::size_t>::max() - N)
	[[nodiscard]] auto pade(std::span<const T> coefficients, T center, Domain domain, PadeOptions<T> options = {})
		-> approximation::Answer<T>
	{
		if (coefficients.size() < M + N + 1)
			return std::unexpected(PadeFailure{PadeError::insufficient_order, M + N + 1 - coefficients.size()});
		Domain local{domain.lower - center, domain.upper - center};
		if (!domain.valid() || !local.valid() || !std::isfinite(center) ||
		    !std::isfinite(options.minimum_pivot_ratio) || options.minimum_pivot_ratio < 0 ||
		    !std::isfinite(options.tolerance) || options.tolerance < 0 || options.tolerance >= 1)
			return std::unexpected(PadeFailure{PadeError::invalid_argument});
		for (auto x : coefficients.first(M + N + 1))
			if (!std::isfinite(x))
				return std::unexpected(PadeFailure{PadeError::non_finite});
		return approximation::candidate<M, N, N>(coefficients, center, local, options, 0);
	}
} // namespace almond::math::polynomial
