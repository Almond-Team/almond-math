#pragma once

#include <span>

#include "almond/math/interop/multiprecision.hpp"
#include "almond/math/polynomial/calculus.hpp"

namespace almond::math::exact
{
	using multiprecision::Rational;
	/// Coefficients in ascending powers. An empty span denotes the zero polynomial.
	[[nodiscard]] auto evaluate(std::span<const Rational> coefficients, const Rational& x) -> Rational;
	using multiprecision::BigInt;
	using Polynomial = polynomial::DynamicPolynomial<Rational>;
	struct Normalized
	{
		Rational content;
		Polynomial primitive;
	};
	[[nodiscard]] auto normalize(Polynomial p) -> Normalized;
	[[nodiscard]] auto cauchy_bound(const Polynomial& p) -> std::optional<Rational>;
	[[nodiscard]] auto import_integers(std::span<const BigInt> coefficients) -> Polynomial;
	template <detail::SupportedCoefficient T, std::size_t Extent>
	[[nodiscard]] auto import_binary(std::span<const T, Extent> coefficients) -> std::expected<Polynomial, NumericError>
	{
		Polynomial p;
		p.coefficients.reserve(coefficients.size());
		for (const auto x : coefficients)
		{
			auto r = multiprecision::from_binary(x);
			if (!r)
				return std::unexpected(r.error());
			p.coefficients.push_back(std::move(*r));
		}
		return p;
	}
	struct Factor
	{
		Polynomial polynomial;
		std::size_t multiplicity;
	};
	struct Factorization
	{
		Rational content;
		std::vector<Factor> factors;
		Polynomial radical;
	};
	[[nodiscard]] auto polynomial_gcd(Polynomial a, Polynomial b) -> Polynomial;
	[[nodiscard]] auto square_free(Polynomial p) -> Factorization;
	enum class Side
	{
		left,
		right
	};
	struct Sturm
	{
		std::vector<Polynomial> terms;
		[[nodiscard]] auto variations(const Rational& x, Side side) const -> std::size_t;
		[[nodiscard]] auto open_count(const Rational& a, const Rational& b) const -> std::size_t;
		[[nodiscard]] auto root_at(const Rational& x) const -> bool;
	};
	/// Input is the product of distinct factors. Domain endpoints are handled separately.
	[[nodiscard]] auto sturm(Polynomial square_free_part) -> Sturm;

	struct Range
	{
		Rational lower, upper;
		auto operator==(const Range&) const -> bool = default;
	};
	struct Root
	{
		Range bounds;
		std::size_t multiplicity;
		auto operator==(const Root&) const -> bool = default;
	};
	struct Limits
	{
		std::size_t subdivisions = 16384, pending = 256, degree = 256, bits = 65536;
	};
	struct Request
	{
		std::optional<Range> domain;
		Rational width{1, 256};
		Limits limits{};
	};
	enum class Status
	{
		complete,
		identically_zero,
		invalid_domain,
		invalid_width,
		step_limit,
		storage_limit,
		invalid_certificate
	};
	struct Statistics
	{
		std::size_t subdivisions{}, counts{}, max_pending{}, max_bits{};
	};
	struct Isolation
	{
		Status status{Status::complete};
		std::vector<Root> roots;
		// Pending open intervals exclude endpoints already reported separately.
		std::vector<Range> unresolved;
		bool unprocessed_domain{};
		Statistics statistics;
	};
	[[nodiscard]] auto isolate(const Polynomial& p, const Request& request = {}) -> Isolation;
	[[nodiscard]] auto verify(const Polynomial& p, const Request& request, const Isolation& certificate) -> bool;
	[[nodiscard]] auto refine(const Polynomial& p, const Request& original, const Isolation& certificate,
	                          const Rational& width) -> Isolation;
} // namespace almond::math::exact
