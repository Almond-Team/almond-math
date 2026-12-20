#include <concepts>
#include <limits>
#include <utility>

#include "almond/math/linalg/rotation.hpp"
#include "almond/math/numbers.hpp"
#include "cases/number_basis.hpp"
#include "runtime_cases.hpp"

namespace
{
	using namespace almond::math;
	template <typename T>
	auto hamilton_compatibility() -> bool
	{
		using Q = linalg::Quat<T>;
		static_assert(std::same_as<Number<numbers::QuaternionAlgebra<-1>, T>, Q> && std::same_as<numbers::Quat<T>, Q>);
		static_assert(std::same_as<decltype(std::declval<const Q&>().coefficients()), const linalg::Vec4<T>&>);
		static_assert(sizeof(Q) == 4 * sizeof(T) && alignof(Q) == alignof(linalg::Vec4<T>));
		constexpr Q q{1, 2, 3, 4};
		constexpr Q i{0, 1, 0, 0};
		constexpr Q j{0, 0, 1, 0};
		static_assert(i * j == hamilton_product(i, j) && i * j == Q{0, 0, 0, 1});
		static_assert(q.coefficients()[0] == 1 && q.coefficients()[1] == 2 && q.coefficients()[2] == 3 &&
		              q.coefficients()[3] == 4);
		static_assert(conjugate(q) == Q{1, -2, -3, -4} && LinearCoefficient<Q>);
		return try_inverse(Q{}) == std::unexpected(NumericError::zero_length) &&
		       try_inverse(Q{std::numeric_limits<T>::infinity(), 0, 0, 0}) ==
		           std::unexpected(NumericError::non_finite) &&
		       try_inverse(Q{std::numeric_limits<T>::denorm_min(), 0, 0, 0}) ==
		           std::unexpected(NumericError::out_of_range);
	}
} // namespace

namespace
{
	template <typename T>
	auto split_quaternions() -> bool
	{
		using Q = numbers::SplitQuat<T>;
		static_assert(std::same_as<Number<numbers::QuaternionAlgebra<1>, T>, Q>);
		static_assert(!std::convertible_to<Q, linalg::Quat<T>>);
		const auto matrix = [](Q q)
		{
			const auto& c = q.coefficients();
			linalg::Mat2<T> m;
			m(0, 0) = c[0] + c[2];
			m(1, 1) = c[0] - c[2];
			m(0, 1) = c[3] - c[1];
			m(1, 0) = c[1] + c[3];
			return m;
		};
		const Q a{2, 3, 4, 5}, b{1, 2, -1, 3}, j{0, 0, 1, 0};
		const auto expected = linalg::compose(matrix(a), matrix(b));
		const auto product = matrix(a * b);
		for (std::size_t i = 0; i < 2; ++i)
			for (std::size_t k = 0; k < 2; ++k)
				if (product(i, k) != expected(i, k))
					return false;
		const auto m = matrix(a);
		return m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0) == quadratic_form(a) && quadratic_form(j) == -1 &&
		       is_invertible(j) && try_inverse(j) == j && !is_invertible(Q{1, 0, 1, 0}) && !try_inverse(Q{1, 0, 1, 0});
	}
} // namespace
namespace
{
	template <typename T>
	auto extensions() -> bool
	{
		using namespace numbers;
		using Q = Quat<T>;
		using D = DualQuat<T>;
		using B = BiQuat<T>;
		static_assert(std::same_as<Number<CentralQuaternion<0>, T>, D> &&
		              std::same_as<Number<CentralQuaternion<-1>, T>, B>);
		static_assert(sizeof(D) == 8 * sizeof(T) && sizeof(B) == 8 * sizeof(T));
		constexpr Q one{1, 0, 0, 0}, i{0, 1, 0, 0}, j{0, 0, 1, 0}, k{0, 0, 0, 1};
		constexpr B x{i, j}, y{j, i};
		static_assert(x * y == B{2 * k, -2 * one} && y * x == B{-2 * k, -2 * one});
		constexpr B z{one + i, 2 * one + j};
		static_assert(conjugate(z) == B{one + i, -(2 * one + j)} && quaternion_conjugate(z) == B{one - i, 2 * one - j});
		static_assert(combined_conjugate(z) == B{one - i, j - 2 * one} &&
		              combined_conjugate(combined_conjugate(z)) == z);
		constexpr D d{i, j};
		const auto inv = try_inverse(d);
		const auto bi = try_inverse(B{one, one});
		const auto identity = coefficient_traits<D>::one();
		return inv && d * *inv == identity && *inv * d == identity && try_powi(d, -1) == inv &&
		       try_solve_left(i, j) == -k && try_solve_right(i, j) == k && try_powi(i, -2) == -one &&
		       !is_invertible(D{Q{}, j}) && !try_inverse(D{Q{}, j}) && !is_invertible(B{one, i}) &&
		       B{one, i} * B{one, -i} == B{} && !try_inverse(B{one, i}) && bi && B{one, one} * *bi == B{one} &&
		       *bi * B{one, one} == B{one};
	}
} // namespace
namespace
{
	template <typename T>
	auto basis_tables() -> bool
	{
		using namespace numbers;
		using Q = Quat<T>;
		using S = SplitQuat<T>;
		using D = DualQuat<T>;
		using B = BiQuat<T>;
		using Ega = ga::Ega3<>;
		using Pga = ga::Pga3<>;
		using tests::cases::compare_basis;
		using tests::cases::SignedBlade;
		constexpr Q one{1, 0, 0, 0}, i{0, 1, 0, 0}, j{0, 0, 1, 0}, k{0, 0, 0, 1};
		const auto four = [](const auto& a)
		{
			const auto& c = a.coefficients();
			return std::array{c[0], c[1], c[2], c[3]};
		};
		const auto eight = [&](const auto& x)
		{
			auto [w, a, b, c] = four(x.real);
			auto [u, d, e, f] = four(x.imaginary);
			return std::array{w, a, b, c, u, d, e, f};
		};
		const std::array<SignedBlade, 4> hamilton{{{0, 1}, {6, -1}, {5, 1}, {3, -1}}},
			split{{{0, 1}, {3, 1}, {1, 1}, {2, -1}}};
		const std::array<SignedBlade, 8> dual{
			{{0, 1}, {12, -1}, {10, 1}, {6, -1}, {15, -1}, {3, -1}, {5, -1}, {9, -1}}};
		const std::array<SignedBlade, 8> bi{{{0, 1}, {6, -1}, {5, 1}, {3, -1}, {7, 1}, {1, 1}, {2, 1}, {4, 1}}};
		return compare_basis<Ega, T>(std::array{one, i, j, k}, hamilton, four) &&
		       compare_basis<Ega, T>(std::array{S{1, 0, 0, 0}, S{0, 1, 0, 0}, S{0, 0, 1, 0}, S{0, 0, 0, 1}}, split,
		                             four) &&
		       compare_basis<Pga, T>(std::array{D{one}, D{i}, D{j}, D{k}, D{{}, one}, D{{}, i}, D{{}, j}, D{{}, k}},
		                             dual, eight) &&
		       compare_basis<Ega, T>(std::array{B{one}, B{i}, B{j}, B{k}, B{{}, one}, B{{}, i}, B{{}, j}, B{{}, k}}, bi,
		                             eight);
	}
} // namespace
auto almond::math::tests::quaternion_numbers() -> bool
{
	return basis_tables<float>() && basis_tables<double>() && extensions<float>() && extensions<double>() &&
	       split_quaternions<float>() && split_quaternions<double>() && hamilton_compatibility<float>() &&
	       hamilton_compatibility<double>();
}
