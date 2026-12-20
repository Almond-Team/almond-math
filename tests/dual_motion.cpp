#include <array>
#include <cmath>
#include <limits>
#include <numbers>

#include "almond/math/ga/pga3.hpp"
#include "runtime_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		struct Local;
		struct World;
		template <typename T>
		auto motion() -> bool
		{
			using Q = linalg::Quat<T>;
			using D = numbers::DualQuat<T>;
			using namespace geometry;
			constexpr T tol = T{64} * std::numeric_limits<T>::epsilon();
			const Q one{1, 0, 0, 0};
			if (try_rigid<Local, World>(D{one, one}) || ga::pga3::try_motor<Local>(D{}) ||
			    try_rigid<Local>(D{2 * one}) ||
			    try_rigid<Local>(D{one, Q{0, 0, std::numeric_limits<T>::infinity(), 0}}))
				return false;
			const auto unit = linalg::UnitQuat<T, Local, World>::from_quat(Q{1, 0, 0, 1});
			if (!unit)
				return false;
			const Rigid<T, Local, World> motion{*unit, Displacement<T, World>{linalg::make_vec<T, World>(2, T{}, T{})}};
			auto dq = to_dual_quat(motion);
			if (!dq)
				return false;
			auto a = ga::pga3::try_motor<Local, World>(*dq);
			auto b = try_rigid<Local, World>(-*dq);
			if (!a || !b)
				return false;
			const Point<T, Local> p{linalg::make_vec<T, Local>(1, T{}, T{})};
			const auto expected = linalg::make_vec<T, World>(2, T{1}, T{});
			for (auto rigid : {motion, a->to_rigid(), *b})
			{
				if (linalg::distance(transform_point(rigid, p).coordinates(), expected) > tol)
					return false;
			}
			const auto other = linalg::UnitQuat<T, World>::from_quat(Q{1, 2, 3, 4});
			if (!other)
				return false;
			const Rigid<T, World> next{*other, Displacement<T, World>{linalg::make_vec<T, World>(-1, T{3}, T{5})}};
			const auto second = to_dual_quat(next);
			if (!second)
				return false;
			const auto both = *second * *dq;
			const auto composed = ga::pga3::Motor<T, Local, World>::make(compose(next, motion));
			if (!composed)
				return false;
			const auto values = composed->coefficients().coefficients();
			const auto& q = both.real.coefficients();
			const auto& d = both.imaginary.coefficients();
			const std::array reference{q[0], -d[1], -d[2], -q[3], -d[3], q[2], -q[1], -d[0]};
			for (std::size_t n = 0; n < 8; ++n)
				if (std::abs(values.at(n) - reference.at(n)) > tol)
					return false;
			const auto restored = ga::pga3::to_dual_quat(*composed);
			return restored && linalg::norm(restored->real - both.real) < tol &&
			       linalg::norm(restored->imaginary - both.imaginary) < tol;
		}
	} // namespace
	auto dual_motion() -> bool
	{
		return motion<float>() && motion<double>();
	}
} // namespace almond::math::tests
