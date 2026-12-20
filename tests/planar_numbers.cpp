#include <cmath>
#include <concepts>
#include <limits>

#include "almond/math/numbers.hpp"
#include "cases/number_basis.hpp"
#include "runtime_cases.hpp"

namespace
{
	using namespace almond::math;
	using namespace almond::math::numbers;
	template <typename L, typename R>
	concept MixedProduct = requires(L a, R b) { a * b; };

	template <typename T>
	constexpr auto basics() -> bool
	{
		static_assert(std::same_as<Number<Quadratic<-1>, T>, Complex<T>>);
		static_assert(std::same_as<Number<Quadratic<0>, T>, Dual<T>>);
		static_assert(std::same_as<Number<Quadratic<1>, T>, SplitComplex<T>>);
		static_assert(!std::convertible_to<T, Dual<T>> && !MixedProduct<Complex<T>, Dual<T>>);
		static_assert(sizeof(Complex<T>) == 2 * sizeof(T));
		constexpr Complex<T> c{2, 3};
		constexpr Dual<T> d{2, 3};
		constexpr SplitComplex<T> s{2, 3};
		return c * c == Complex<T>{-5, 12} && d * d == Dual<T>{4, 12} && s * s == SplitComplex<T>{13, 12} &&
		       d + (-d) == Dual<T>{} && d - Dual<T>{T{2}} == Dual<T>{0, 3};
	}
	static_assert(basics<float>() && basics<double>());
} // namespace
namespace
{
	template <typename T>
	auto arithmetic() -> bool
	{
		for (int exponent :
		     {-std::numeric_limits<T>::max_exponent * 3 / 5, std::numeric_limits<T>::max_exponent * 3 / 5, -60, 60})
		{
			auto s = std::ldexp(T{1}, exponent);
			auto inverse = try_inverse(Dual<T>{s, s});
			if (!inverse || *inverse != Dual<T>{1 / s, -1 / s})
				return false;
		}
		const Complex<T> i{0, 1};
		const SplitComplex<T> j{0, 1};
		const Dual<T> epsilon{0, 1};
		return try_powi(i, -1) == -i && try_powi(j, -3) == j && try_powi(epsilon, 0) == Dual<T>{1, 0} &&
		       try_powi(epsilon, 2) == Dual<T>{} && conjugate(epsilon) == -epsilon && T{2} * j == j * T{2} &&
		       try_solve_left(i, i) == Complex<T>{1, 0} && try_solve_right(j, j) == SplitComplex<T>{1, 0} &&
		       try_inverse(epsilon) == std::unexpected(NumericError::zero_divisor) &&
		       try_inverse(SplitComplex<T>{1, 1}) == std::unexpected(NumericError::zero_divisor) &&
		       try_inverse(Complex<T>{std::numeric_limits<T>::infinity(), 1}) ==
		           std::unexpected(NumericError::non_finite) &&
		       try_inverse(Dual<T>{std::numeric_limits<T>::denorm_min(), 0}) ==
		           std::unexpected(NumericError::out_of_range);
	}
} // namespace

namespace
{
	template <typename T>
	auto functions() -> bool
	{
		const auto matches = [](const auto& result, T real, T imaginary)
		{
			constexpr T tol = 16 * std::numeric_limits<T>::epsilon();
			return result && std::abs(result->real - real) <= tol && std::abs(result->imaginary - imaginary) <= tol;
		};
		const Complex<T> c{1, 2};
		const std::complex<T> expected{1, 2};
		const auto equivalent = [&](const auto& result, std::complex<T> value)
		{
			return matches(result, value.real(), value.imag());
		};
		if (!equivalent(try_exp(c), std::exp(expected)) || !equivalent(try_sin(c), std::sin(expected)) ||
		    !equivalent(try_cos(c), std::cos(expected)) || !equivalent(try_sqrt(c), std::sqrt(expected)) ||
		    !equivalent(try_log(c), std::log(expected)))
			return false;
		const Dual<T> d{1, 2};
		const SplitComplex<T> s{2, 1};
		const T three = 3;
		const auto split = [&](const auto& result, T plus, T minus)
		{
			return matches(result, (plus + minus) / 2, (plus - minus) / 2);
		};
		return matches(try_sqrt(Complex<T>{-1, T{0}}), 0, 1) && matches(try_sqrt(Complex<T>{-1, -T{0}}), 0, -1) &&
		       matches(try_sin(d), std::sin(T{1}), 2 * std::cos(T{1})) &&
		       matches(try_cos(d), std::cos(T{1}), -2 * std::sin(T{1})) && matches(try_log(d), 0, 2) &&
		       matches(try_exp(d), std::exp(T{1}), 2 * std::exp(T{1})) && matches(try_sqrt(d), 1, 1) &&
		       !try_sqrt(Dual<T>{0, 1}) && !try_log(SplitComplex<T>{1, 1}) && !try_sqrt(SplitComplex<T>{1, 2}) &&
		       !try_log(Complex<T>{}) && split(try_exp(s), std::exp(three), std::exp(T{1})) &&
		       split(try_sin(s), std::sin(three), std::sin(T{1})) &&
		       split(try_cos(s), std::cos(three), std::cos(T{1})) && split(try_log(s), std::log(three), 0) &&
		       split(try_sqrt(s), std::sqrt(three), 1);
	}
} // namespace
namespace
{
	template <typename T, typename Algebra, int S>
	auto planar_basis(tests::cases::SignedBlade generator) -> bool
	{
		using N = Extension<T, S>;
		return tests::cases::compare_basis<Algebra, T>(std::array{N{1, 0}, N{0, 1}},
		                                               std::array{tests::cases::SignedBlade{0, 1}, generator},
		                                               [](N n)
		                                               {
														   return std::array{n.real, n.imaginary};
													   });
	}
	template <typename T>
	auto bases() -> bool
	{
		return planar_basis<T, ga::Ega3<>, -1>({3, 1}) && planar_basis<T, ga::Pga3<>, 0>({15, -1}) &&
		       planar_basis<T, ga::Ega3<>, 1>({1, 1});
	}
} // namespace
auto almond::math::tests::planar_numbers() -> bool
{
	for (auto s : {std::ldexp(1.0, 600), std::ldexp(1.0, -600)})
	{
		if (try_inverse(Dual<double>{s, s}) != Dual<double>{1 / s, -1 / s})
			return false;
	}
	return bases<float>() && bases<double>() && arithmetic<float>() && arithmetic<double>() && functions<float>() &&
	       functions<double>();
}
