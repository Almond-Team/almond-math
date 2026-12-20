#pragma once
#include "almond/math/linalg/matrix_ops.hpp"
#include "almond/math/linalg/quaternion.hpp"
#include "almond/math/numbers/extension.hpp"
namespace almond::math::spin
{
	enum class Module
	{
		phase,
		pauli,
		left,
		right
	};
	template <Module Rep, typename F>
	struct SpinorTag {};
	template <Module Rep, typename F = void>
	using Carrier = VectorSpace<Rep == Module::phase ? 1 : 2, SpinorTag<Rep, F>>;
	template <Module Rep, typename T = float, typename F = void>
	using Spinor = Element<Carrier<Rep, F>, numbers::Complex<T>>;
	template <Module Rep, typename T, typename From, typename To>
	using Representation = linalg::LinearMap<Carrier<Rep, From>, Carrier<Rep, To>, numbers::Complex<T>>;
	template <typename T = float, typename From = void, typename To = From>
	struct Spin3
	{
		using Unit = linalg::UnitQuat<T, From, To>;
		Unit value;
		explicit constexpr Spin3(Unit q) noexcept : value(q) {}
		[[nodiscard]] static constexpr auto identity() noexcept -> Spin3
		requires std::same_as<From, To>
		{
			return Spin3{Unit::identity()};
		}
		[[nodiscard]] constexpr auto raw() const noexcept
		{
			return value.raw();
		}
		[[nodiscard]] auto opposite() const noexcept
		{
			return Spin3{*Unit::from_quat(-raw())};
		}
	};
} // namespace almond::math::spin
