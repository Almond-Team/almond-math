#include <array>
#include <exception>

#include "almond/math/linalg/vector.hpp"
#include "almond/math/numeric.hpp"
#include "precision_peer.hpp"
#include "test_runner.hpp"

auto multicomplex() -> bool;
#ifdef ALMOND_TEST_CERES
auto polynomial_ceres() -> bool;
#endif
#ifdef ALMOND_TEST_SMOOTH
auto polynomial_smooth() -> bool;
#endif
auto root_cases() -> bool;
auto polynomial() -> bool;
auto interpolation() -> bool;
auto quadrature() -> bool;
auto ode() -> bool;
auto numerical_cost() -> bool;
auto compact_numbers() -> bool;
auto fixed_accumulation() -> bool;
auto intervals() -> bool;
#ifdef ALMOND_TEST_PREDICATES
auto orientation_reference() -> bool;
#endif

#ifdef ALMOND_TEST_MULTIPRECISION
#include "almond/math/interop/multiprecision.hpp"
auto exact_numbers() -> bool;
auto precision_ranges() -> bool;
auto interval_exact() -> bool;
auto expansion_exact() -> bool;
#endif
#ifdef ALMOND_TEST_EXACT
#include "almond/math/interop/exact.hpp"
auto exact_roots() -> bool;
#endif
#ifdef ALMOND_TEST_MPFR
#include "almond/math/interop/mpfr.hpp"
auto directed_precision() -> bool;
#endif
#ifdef ALMOND_TEST_NUMERICAL_COMPARE
auto numerical_comparisons() -> bool;
auto numerical_conformance() -> bool;
#endif

namespace
{
	auto profiles() -> bool
	{
		using namespace almond::math;
		const auto v = linalg::make_vec(2.f, 3.f, 5.f);
		const auto receipt = tests::precision_peer(v);
		if (receipt.size != sizeof(v) || receipt.alignment != alignof(decltype(v)) || receipt.sum != numeric::sum(v) ||
		    receipt.inverse != numeric::rsqrt(2.f, numeric::RsqrtPolicy::precise) || receipt.data[1] != v[1])
			return false;
#ifdef ALMOND_TEST_MULTIPRECISION
		const multiprecision::BigInt scale = multiprecision::BigInt{1} << 200;
		const multiprecision::Rational third{scale, 3 * scale};
		if (third * 3 != 1)
			return false;
#endif
#ifdef ALMOND_TEST_EXACT
		const std::array<exact::Rational, 3> polynomial{-1, 0, 9};
		if (exact::evaluate(polynomial, third) != 0)
			return false;
#endif
#ifdef ALMOND_TEST_MPFR
		if (mpfr::version() != MPFR_VERSION_STRING)
			return false;
#endif
		return true;
	}
} // namespace

auto main() -> int
try
{

	return almond::math::tests::run_cases({
		{profiles, "Numerical profiles failed.\n"},
		{multicomplex, "Multicomplex numbers failed.\n"},
#ifdef ALMOND_TEST_CERES
		{polynomial_ceres, "Ceres polynomial comparison failed.\n"},
#endif
#ifdef ALMOND_TEST_SMOOTH
		{polynomial_smooth, "Smooth basis comparison failed.\n"},
#endif
#ifdef ALMOND_TEST_EXACT
		{exact_roots, "Exact polynomial isolation failed.\n"},
#endif
		{root_cases, "Numerical roots failed.\n"},
		{polynomial, "Polynomial algebra failed.\n"},
		{interpolation, "Interpolation failed.\n"},
		{quadrature, "Quadrature failed.\n"},
		{ode, "ODE integration failed.\n"},
		{numerical_cost, "Numerical counters failed.\n"},
		{compact_numbers, "Compact formats failed.\n"},
		{fixed_accumulation, "Fixed accumulation failed.\n"},
		{intervals, "Interval arithmetic failed.\n"},
#ifdef ALMOND_TEST_PREDICATES
		{orientation_reference, "Adaptive orientations failed.\n"},
#endif
#ifdef ALMOND_TEST_MPFR
		{directed_precision, "MPFR rounding failed.\n"},
#endif
#ifdef ALMOND_TEST_MULTIPRECISION
		{exact_numbers, "Multiprecision arithmetic failed.\n"},
		{precision_ranges, "Multiprecision ranges failed.\n"},
		{interval_exact, "Exact interval bounds failed.\n"},
		{expansion_exact, "Expansion arithmetic failed.\n"},
#endif
#ifdef ALMOND_TEST_NUMERICAL_COMPARE
		{numerical_comparisons, "Numerical comparisons failed.\n"},
		{numerical_conformance, "Independent checks failed.\n"},
#endif
	});
}
catch (const std::exception& error)
{
	std::fprintf(stderr, "Unhandled numerical test exception: %s\n", error.what());
	return EXIT_FAILURE;
}
