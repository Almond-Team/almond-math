#include <limits>

#include "almond/math/numbers.hpp"
#include "extended_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		using namespace numbers;
		template <class T>
		auto verify() -> bool
		{
			using O = Number<OctonionAlgebra, T>;
			using Q = Number<QuaternionAlgebra<-1>, T>;
			using B = BiQuat<T>;
			using M = Multicomplex<T, 3>;
			static_assert(std::same_as<O, Octonion<T>> && std::same_as<Q, linalg::Quat<T>>);
			static_assert(!std::convertible_to<T, O> && !std::convertible_to<Q, O> && !std::convertible_to<O, Q>);
			static_assert(!std::convertible_to<O, B> && !std::convertible_to<B, O> && !std::convertible_to<O, M> &&
			              !std::convertible_to<M, O> && !std::convertible_to<B, M> && !std::convertible_to<M, B>);
			static_assert(!coefficient_traits<O>::associative);
			const Q one{1, 0, 0, 0}, i{0, 1, 0, 0}, j{0, 0, 1, 0}, k{0, 0, 0, 1};
			const O x{one + i, one}, ell{Q{}, one}, unit{1};
			if (x * conjugate(x) != O{3} || norm_squared(x) != 3 || std::abs(norm(x) - std::sqrt(T{3})) > T{1e-6} ||
			    conjugate(conjugate(x)) != x || O{i} * O{j} != O{k} || O{j} * O{i} != -O{k})
				return false;
			const auto inverse = try_inverse(x);
			if (!inverse || norm(x * *inverse - unit) > T{1e-6} || norm(*inverse * x - unit) > T{1e-6})
				return false;
			for (auto q : {i, j, k})
				if (O{q} * ell != O{Q{}, q} || O{q} * O{q} != -unit)
					return false;
			const auto huge = O{std::numeric_limits<T>::max()};
			return try_inverse(O{}).error() == NumericError::zero_divisor &&
			       try_inverse(O{std::numeric_limits<T>::infinity()}).error() == NumericError::non_finite &&
			       norm(huge * try_inverse(huge).value() - unit) < T{1e-6} && try_powi(x, -1) == inverse &&
			       try_powi(x, 0) == unit && try_powi(x, 3) == (x * x) * x &&
			       try_powi(ell, std::numeric_limits<int>::min()) == unit &&
			       try_powi(O{}, -1).error() == NumericError::zero_divisor;
		}
	} // namespace
	auto fractal_octonion() -> bool
	{
		return verify<float>() && verify<double>();
	}
} // namespace almond::math::tests
