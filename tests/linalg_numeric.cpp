#include <cmath>
#include <concepts>
#include <expected>
#include <limits>
#include <numbers>

#include "almond/math/linalg.hpp"
#include "runtime_cases.hpp"

namespace almond::math::tests
{
	namespace
	{
		struct Object;
		struct World;

		template <typename Q, typename V>
		concept Rotatable = requires(Q rotation, V vector) { linalg::rotate(rotation, vector); };

		static_assert(!Rotatable<linalg::Quat<float>, linalg::Vec3<float>>);

		template <typename T>
		auto quaternion_rotations() -> bool
		{
			using namespace linalg;
			using Rotation = UnitQuat<T>;
			constexpr auto tolerance = T{64} * std::numeric_limits<T>::epsilon();
			const auto x_axis = make_vec(T{1}, T{0}, T{0});
			const auto y_axis = make_vec(T{0}, T{1}, T{0});
			const auto z_axis = make_vec(T{0}, T{0}, T{1});
			const auto product = hamilton_product(Quat<T>{T{}, x_axis}, Quat<T>{T{}, y_axis});
			const auto quarter = std::numbers::pi_v<T> / T{2};
			const auto around_x = Rotation::from_axis_angle(x_axis, quarter);
			const auto around_y = Rotation::from_axis_angle(y_axis, quarter);
			const auto half_turn = Rotation::from_axis_angle(z_axis, std::numbers::pi_v<T>);
			if (!around_x || !around_y || !half_turn)
			{
				return false;
			}
			const auto combined = compose(*around_y, *around_x);
			const auto recovered = try_rotation(to_matrix(combined));
			const auto reversed_sign = Rotation::from_quat(Quat<T>{scale(around_x->raw().coefficients(), T{-1})});
			if (!recovered || !reversed_sign)
			{
				return false;
			}
			const auto recovered_half = try_rotation(to_matrix(*half_turn));
			const auto midpoint = slerp(*around_x, *reversed_sign, T{1} / T{2});
			const auto expected = rotate(*around_y, rotate(*around_x, y_axis));
			auto reflection = to_matrix(Rotation::identity());
			reflection(0, 0) = T{-1};
			const auto rejected = try_rotation(reflection);
			const auto zero = Rotation::from_quat(Quat<T>{});
			return product.real() == T{} && dot(product.imaginary(), z_axis) == T{1} && recovered_half &&
			       distance(rotate(*recovered_half, x_axis), scale(x_axis, T{-1})) <= tolerance &&
			       distance(rotate(*recovered, y_axis), expected) <= tolerance &&
			       distance(rotate(combined, y_axis), expected) <= tolerance &&
			       distance(apply(to_matrix(combined), y_axis), expected) <= tolerance &&
			       distance(rotate(compose(*around_x, *around_y), y_axis), expected) > tolerance && midpoint &&
			       distance(rotate(*midpoint, y_axis), rotate(*around_x, y_axis)) <= tolerance && !zero &&
			       zero.error() == NumericError::zero_length && !rejected &&
			       rejected.error() == NumericError::invalid_argument;
		}

		template <typename T>
		auto checked_arithmetic() -> bool
		{
			using namespace linalg;
			constexpr auto limit = std::numeric_limits<T>::max();
			constexpr auto tiny = std::numeric_limits<T>::min();
			constexpr auto tolerance = T{16} * std::numeric_limits<T>::epsilon();
			const auto normalized_large = try_normalize(make_vec(limit, limit));
			const auto normalized_small = try_normalize(make_vec(tiny, tiny));
			const auto zero = try_normalize(Vec2<T>{});
			const auto infinity = std::numeric_limits<T>::infinity();
			const auto invalid = try_normalize(make_vec(infinity, std::numeric_limits<T>::quiet_NaN()));
			LinearMap<VectorSpace<3, Object>, VectorSpace<3, World>, T> map;
			constexpr auto small_scale = T{1} / T{1'000'000};
			map(0, 1) = small_scale;
			map(1, 0) = small_scale;
			map(2, 2) = small_scale;
			const auto inverse = try_inverse(map);
			static_assert(
				std::same_as<
					decltype(inverse),
					const std::expected<LinearMap<VectorSpace<3, World>, VectorSpace<3, Object>, T>, NumericError>>);
			if (!inverse || !normalized_large || !normalized_small)
			{
				return false;
			}
			const auto identity = compose(*inverse, map);
			constexpr auto threshold = T{1} / T{1'000};
			map(0, 1) *= small_scale;
			const auto conditioned = try_inverse(map, threshold);
			map(0, 1) = T{};
			const auto singular = try_inverse(map);
			map(0, 1) = infinity;
			const auto non_finite = try_inverse(map);
			return std::abs(length(*normalized_large) - T{1}) <= tolerance &&
			       std::abs(length(*normalized_small) - T{1}) <= tolerance &&
			       std::abs(identity(0, 0) - T{1}) <= tolerance && std::abs(identity(2, 2) - T{1}) <= tolerance &&
			       identity(0, 1) == T{} && !zero && zero.error() == NumericError::zero_length && !invalid &&
			       invalid.error() == NumericError::non_finite && !conditioned &&
			       conditioned.error() == NumericError::ill_conditioned && !singular &&
			       singular.error() == NumericError::singular && !non_finite &&
			       non_finite.error() == NumericError::non_finite;
		}

		template <typename T>
		auto vector_functions() -> bool
		{
			using namespace linalg;
			const auto parallel = make_vec(T{0}, T{-1}, T{0});
			const auto normal = make_vec(T{0}, T{1}, T{0});
			const auto grazing = make_vec(T{1}, T{0}, T{0});
			const auto transmitted = try_refract(parallel, normal, T{1});
			const auto total = try_refract(grazing, normal, T{2});
			const auto invalid = try_refract(grazing, normal, T{0});
			const auto non_finite = try_refract(grazing, normal, std::numeric_limits<T>::infinity());
			constexpr auto expected_length = T{5};
			constexpr auto half = T{1} / T{2};
			return length(make_vec(T{3}, T{4})) == expected_length && distance(parallel, normal) == T{2} &&
			       dot(mix(parallel, normal, half), normal) == T{0} && dot(clamp(normal, T{}, half), normal) == half &&
			       dot(reflect(parallel, normal), normal) == T{1} && transmitted &&
			       dot(*transmitted, parallel) == T{1} && !total &&
			       total.error() == NumericError::total_internal_reflection && !invalid &&
			       invalid.error() == NumericError::invalid_argument && !non_finite &&
			       non_finite.error() == NumericError::non_finite;
		}
	} // namespace

	auto linalg_numeric() -> bool
	{
		return vector_functions<float>() && vector_functions<double>() && checked_arithmetic<float>() &&
		       checked_arithmetic<double>() && quaternion_rotations<float>() && quaternion_rotations<double>();
	}
} // namespace almond::math::tests
