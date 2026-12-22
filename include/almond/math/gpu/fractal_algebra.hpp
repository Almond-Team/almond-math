#pragma once

#include <array>
#include <cstdint>
#include <span>

#include "almond/math/fractals/algebraic.hpp"
#include "almond/math/gpu/fractals.hpp"

namespace almond::math::gpu::fractals
{
	enum class Algebra : Word
	{
		complex,
		dual,
		split,
		quaternion,
		split_quaternion,
		bicomplex,
		biquaternion,
		tricomplex,
		octonion
	};
	using Components = std::array<float, 8>;
	constexpr auto width(Algebra a) noexcept -> Word
	{
		return Word(a) < 3 ? 2 : Word(a) < 6 ? 4 : Word(a) < 9 ? 8 : 0;
	}
	template <class N>
	inline constexpr Algebra algebra = []
	{
		using namespace numbers;
		if constexpr (std::same_as<N, Complex<float>>)
			return Algebra::complex;
		else if constexpr (std::same_as<N, Dual<float>>)
			return Algebra::dual;
		else if constexpr (std::same_as<N, SplitComplex<float>>)
			return Algebra::split;
		else if constexpr (std::same_as<N, linalg::Quat<float>>)
			return Algebra::quaternion;
		else if constexpr (std::same_as<N, SplitQuat<float>>)
			return Algebra::split_quaternion;
		else if constexpr (std::same_as<N, Multicomplex<float, 2>>)
			return Algebra::bicomplex;
		else if constexpr (std::same_as<N, BiQuat<float>>)
			return Algebra::biquaternion;
		else if constexpr (std::same_as<N, Multicomplex<float, 3>>)
			return Algebra::tricomplex;
		else if constexpr (std::same_as<N, Octonion<float>>)
			return Algebra::octonion;
		else
			return Algebra{UINT32_MAX};
	}();
	namespace exchange
	{
		template <class N>
		constexpr auto write(const N& value, float* out) -> float*
		{
			if constexpr (std::same_as<N, float>)
			{
				*out = value;
				return out + 1;
			}
			else if constexpr (requires { value.coefficients(); })
			{
				for (unsigned j = 0; j < 4; ++j)
					out[j] = value.coefficients()[j];
				return out + 4;
			}
			else if constexpr (requires { value.a; })
				return write(value.b, write(value.a, out));
			else
				return write(value.imaginary, write(value.real, out));
		}
	} // namespace exchange
	template <class N>
	requires(width(algebra<N>) != 0)
	[[nodiscard]] constexpr auto components(const N& value) -> Components
	{
		Components result{};
		exchange::write(value, result.data());
		return result;
	}
	struct AlgebraInput
	{
		Word schema;
		Algebra kind;
		Word id, order, first, limit, lanes, reserved;
		Components z, c, dz, a, b;
		[[nodiscard]] constexpr auto valid(Algebra required) const -> bool
		{
			return schema == version && kind == required && lanes && lanes == width(kind) && order <= 4 &&
			       first <= limit && reserved == 0;
		}
	};
	struct AlgebraState
	{
		Word schema;
		Algebra kind;
		Word id, index;
		Status status;
		Word derivative_status, lanes, order;
		Components z, dz;
	};
	static_assert(sizeof(AlgebraInput) == 192 && offsetof(AlgebraInput, b) == 160);
	static_assert(sizeof(AlgebraState) == 96 && offsetof(AlgebraState, dz) == 64);

	template <class N>
	requires(width(algebra<N>) != 0)
	[[nodiscard]] constexpr auto pack_algebra(const almond::math::fractals::AlgebraicMap<N>& map, N initial,
	                                          N direction, Word id, Word first, Word limit) -> AlgebraInput
	{
		return {version,
		        algebra<N>,
		        id,
		        Word(map.order),
		        first,
		        limit,
		        width(algebra<N>),
		        0,
		        components(initial),
		        components(map.c),
		        components(direction),
		        components(map.a),
		        components(map.b)};
	}
} // namespace almond::math::gpu::fractals
