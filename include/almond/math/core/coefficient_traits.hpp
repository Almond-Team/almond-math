#pragma once

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace almond::math
{
	template <typename T>
	struct coefficient_traits;

	namespace detail
	{
		template <typename T>
		concept SupportedCoefficient = std::same_as<T, float> || std::same_as<T, double>;

		template <typename T>
		concept IntegralCoefficient = std::same_as<T, std::int32_t> || std::same_as<T, std::uint32_t>;

		template <typename T>
		concept ValueCoefficient = SupportedCoefficient<T> ||
		                           (requires { typename coefficient_traits<T>::storage_type; } &&
		                            std::same_as<typename coefficient_traits<T>::storage_type, T> &&
		                            std::is_nothrow_default_constructible_v<T> &&
		                            std::is_nothrow_copy_constructible_v<T> && std::is_nothrow_copy_assignable_v<T> &&
		                            std::is_nothrow_move_constructible_v<T> && std::is_nothrow_move_assignable_v<T>);

		template <typename T>
		concept StorageCoefficient = ValueCoefficient<T> || IntegralCoefficient<T>;

		template <typename T>
		concept SmoothCoefficient =
			SupportedCoefficient<T> || (ValueCoefficient<T> && requires { requires coefficient_traits<T>::smooth; });
	} // namespace detail

	template <detail::SupportedCoefficient T>
	struct coefficient_traits<T>
	{
		using storage_type = T;
		using compute_type = T;
		using accumulator_type = T;
		static constexpr bool commutative = true;
		/// The caller supplies the positive number of terms in a normalized projection.
		[[nodiscard]] static constexpr auto divide_by_count(T value, std::size_t count) noexcept -> T
		{
			return value / static_cast<T>(count);
		}
		[[nodiscard]] static constexpr auto conjugate(T x) noexcept -> T
		{
			return x;
		}
		[[nodiscard]] static constexpr auto zero() noexcept -> T
		{
			return T{0};
		}

		[[nodiscard]] static constexpr auto one() noexcept -> T
		{
			return T{1};
		}
	};

	template <typename T>
	concept ZeroCoefficient = detail::ValueCoefficient<T> && requires {
		{
			coefficient_traits<T>::zero()
		} noexcept -> std::same_as<T>;
	};
	template <typename T>
	concept UnitCoefficient = detail::ValueCoefficient<T> && requires {
		{
			coefficient_traits<T>::one()
		} noexcept -> std::same_as<T>;
	};
	template <typename T>
	concept AdditiveCoefficient = detail::ValueCoefficient<T> && requires(T a, T b) {
		{
			a + b
		} noexcept -> std::same_as<T>;
	};
	template <typename T>
	concept SubtractableCoefficient = detail::ValueCoefficient<T> && requires(T a, T b) {
		{
			a - b
		} noexcept -> std::same_as<T>;
	};
	template <typename T>
	concept NegatableCoefficient = detail::ValueCoefficient<T> && requires(T a) {
		{
			-a
		} noexcept -> std::same_as<T>;
	};
	template <typename T>
	concept MultiplicativeCoefficient = detail::ValueCoefficient<T> && requires(T a, T b) {
		{
			a * b
		} noexcept -> std::same_as<T>;
	};
	template <typename T>
	concept DivisibleCoefficient = detail::ValueCoefficient<T> && requires(T a, T b) {
		{
			a / b
		} noexcept -> std::same_as<T>;
	};
	template <typename T>
	concept OrderedCoefficient = detail::ValueCoefficient<T> && std::totally_ordered<T>;
	template <typename T>
	concept InvolutiveCoefficient = detail::ValueCoefficient<T> && requires(T a) {
		{
			coefficient_traits<T>::conjugate(a)
		} noexcept -> std::same_as<T>;
	};
	template <typename T>
	concept ContractionCoefficient = AdditiveCoefficient<T> && MultiplicativeCoefficient<T>;
	template <typename T>
	concept LinearCoefficient = ZeroCoefficient<T> && ContractionCoefficient<T>;

	template <typename T>
	using compute_t = typename coefficient_traits<T>::compute_type;
	template <typename T>
	using accumulator_t = typename coefficient_traits<T>::accumulator_type;

	template <typename T>
	concept ComputeCoefficient = detail::ValueCoefficient<T> && requires(const T& value) {
		{
			static_cast<compute_t<T>>(value)
		} noexcept -> std::same_as<compute_t<T>>;
	};

	template <typename T, typename A>
	concept AccumulatesInto =
		ComputeCoefficient<T> && ZeroCoefficient<A> && AdditiveCoefficient<A> && requires(compute_t<T> term) {
			{
				A{term}
			} noexcept -> std::same_as<A>;
		};
	/// An algebraic law, independent of the existence of operator* or a total order.
	template <typename T>
	concept CommutativeCoefficient =
		MultiplicativeCoefficient<T> && requires { requires coefficient_traits<T>::commutative; };
	template <typename T>
	concept AverageCoefficient = AdditiveCoefficient<T> && requires(T value, std::size_t count) {
		{
			coefficient_traits<T>::divide_by_count(value, count)
		} noexcept -> std::same_as<T>;
	};
} // namespace almond::math
