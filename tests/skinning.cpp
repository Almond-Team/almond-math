#include "almond/math/ga/pga3/skin_palette.hpp"
#include "almond/math/geometry/rigid_motion.hpp"
#include "almond/math/geometry/skinning.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace geometry;
		template <typename T>
		auto palette() -> bool
		{
			using B = SkinBone<T, void>;
			using Q = linalg::Quat<T>;
			Rigid<T, void> r{linalg::UnitQuat<T>::identity(),
			                 Displacement<T, void>{linalg::make_vec(T{2}, T{4}, T{6})}};
			auto bone = B::make(r);
			if (!bone)
				return false;
			auto a = to_affine(r);
			auto motor = ga::pga3::motor(*bone);
			if (!motor || !B::make(a))
				return false;
			auto b = ga::pga3::skin_bone(*motor);
			if (!b || b->pair().real != Q{1, 0, 0, 0} || b->pair().imaginary != Q{0, 1, 2, 3} ||
			    b->rigid().translation.coordinates()[2] != 6)
				return false;
			if (B::make(numbers::DualQuat<T>{Q{1, 0, 0, 0}, Q{1, 0, 0, 0}}))
				return false;
			a.linear(0, 0) = -1;
			if (B::make(a))
				return false;
			a.linear(0, 0) = 2;
			if (B::make(a))
				return false;
			a.linear(0, 0) = 1;
			a.linear(0, 1) = T{0.25};
			return !B::make(a);
		}
		template <typename T>
		auto signs() -> bool
		{
			using B = SkinBone<T, void>;
			using Q = linalg::Quat<T>;
			using D = numbers::DualQuat<T>;
			auto bone = [](Q q)
			{
				return *B::make(D{q, Q{0, 1, 0, 0} * q});
			};
			auto a = bone(Q{1, 0, 0, 0});
			auto b = bone(Q{0, 0, 0, 1});
			const Point<T> p{linalg::make_vec(T{1}, T{}, T{})};
			const auto expected = linalg::make_vec(T{2}, T{1}, T{});
			std::array bones{a, b, a, b};
			for (int signs = 0; signs < 16; ++signs)
			{
				auto v = bones;
				for (size_t i = 0; i < 4; ++i)
					if (signs & (1 << i))
						v[i] = *B::make(-v[i].pair());
				for (T w : {T{1}, std::numeric_limits<T>::max(), std::numeric_limits<T>::min()})
				{
					auto result = dqs4(v, {w, w, w, w});
					if (!result || linalg::distance(transform_point(*result, p).coordinates(), expected) >
					                   32 * std::numeric_limits<T>::epsilon())
						return false;
				}
			}
			auto single = dqs4(bones, {0, 1, 0, 0});
			return single && transform_point(*single, p).coordinates()[0] == 1 && !dqs4(bones, {0, 0, 0, 0}) &&
			       !dqs4(bones, {-1, 1, 0, 0}) && !dqs4(bones, {std::numeric_limits<T>::infinity(), 1, 1, 1}) &&
			       !dqs4(bones, {1, 1, std::numeric_limits<T>::quiet_NaN(), 0}) &&
			       !blending::normalize_pair(Q{std::numeric_limits<T>::epsilon(), 0, 0, 0}, Q{});
		}
		template <typename T>
		auto cylinder() -> bool
		{
			using B = SkinBone<T, void>;
			auto make = [](T s, T x)
			{
				return *B::make(
					Rigid<T>{*linalg::UnitQuat<T>::from_quat(linalg::Quat<T>{std::sqrt(1 - s * s), 0, 0, s}),
					         Displacement<T>{linalg::make_vec(x, T{}, T{})}});
			};
			auto a = make(T{0.5}, 0), b = make(T{-0.5}, 0), c = make(0, 4), d = make(0, 2);
			auto bones = std::array{a, b, c, d};
			auto ma = to_affine(a.rigid()), mb = to_affine(b.rigid());
			auto lbs = lbs4(std::array{ma, mb, ma, mb}, {1, 1, 0, 0});
			auto dq = dqs4(bones, {1, 1, 0, 0});
			auto tr = dqs4(bones, {0, 0, 1, 1});
			auto one = dqs4(bones, {1, 0, 0, 0});
			T eps = T{64} * std::numeric_limits<T>::epsilon();
			if (!lbs || !dq || !tr || !one)
				return false;
			for (int k = 0; k < 32; ++k)
			{
				auto v = linalg::make_vec(std::cos(T(k)), std::sin(T(k)), T{});
				Point<T> p{v};
				if (linalg::distance(transform_point(*dq, p).coordinates(), v) > eps ||
				    linalg::distance(transform_point(*lbs, p).coordinates(), v * T{0.5}) > eps)
					return false;
				if (linalg::distance(transform_point(*tr, p).coordinates(), v + linalg::make_vec(T{3}, T{}, T{})) >
				        eps ||
				    linalg::distance(transform_normal(*tr, Normal<T>{v}).coordinates(), v) > eps ||
				    linalg::distance(transform_direction(*tr, Direction<T>{v}).coordinates(), v) > eps)
					return false;
				if (linalg::distance(transform_normal(*one, Normal<T>{v}).coordinates(),
				                     transform_point(a.rigid(), p).coordinates()) > eps)
					return false;
				for (int h = 0; h <= 8; ++h)
				{
					auto motion = dqs4(bones, {T(h), T(8 - h), 0, 0});
					auto result =
						transform_point(*motion, Point<T>{v + linalg::make_vec(T{}, T{}, T(h))}).coordinates();
					if (std::abs(std::hypot(result[0], result[1]) - 1) > eps || std::abs(result[2] - T(h)) > eps)
						return false;
				}
			}
			return true;
		}
	} // namespace
	auto skinning() -> bool
	{
		return cylinder<float>() && cylinder<double>() && signs<float>() && signs<double>() && palette<float>() &&
		       palette<double>();
	}
} // namespace almond::math::tests
