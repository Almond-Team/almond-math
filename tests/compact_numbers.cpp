#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "almond/math/calculus/jet.hpp"
#include "almond/math/gpu/layout.hpp"
#include "almond/math/gpu/packing.hpp"
#include "almond/math/numbers/compact.hpp"
#include "almond/math/numbers/detail/compact_codec.hpp"
#include "almond/math/numeric.hpp"
#include "almond/math/tensor.hpp"

namespace
{
	using namespace almond::math;
	using namespace numbers;
	using namespace gpu;
	constexpr CompactMember packed{CompactStorage::packed_word, 0, 4, 4};
	constexpr CompactMember native{CompactStorage::binary16, 2, 2, 2};
	static_assert(check_compact(packed, packed, CompactArithmetic::fp32, {}));
	static_assert(check_compact(native, native, CompactArithmetic::fp32, {true}));
	static_assert(!check_compact(native, native, CompactArithmetic::fp16, {true}));
	static_assert(!check_compact(native, native, CompactArithmetic::bf16, {true, true}));
	static_assert(!check_compact(native, native, CompactArithmetic::fp32, {}));
	static_assert(!check_compact(native, {CompactStorage::binary16, 0, 2, 2}, CompactArithmetic::fp32, {true}));
	static_assert(!check_compact(native, {CompactStorage::binary16, 2, 4, 2}, CompactArithmetic::fp32, {true}));
	static_assert(!check_compact(native, {CompactStorage::binary16, 2, 2, 4}, CompactArithmetic::fp32, {true}));
	static_assert(pack_bfloat2x16({1.f, -0.f}) == 0x80003f80u);
	static_assert(std::bit_cast<unsigned>(unpack_bfloat2x16(0x7f800001)[0]) == 0x10000u);
	struct World;
	template <class L, class R>
	concept Sum = requires(L lhs, R rhs) { lhs + rhs; };
	static_assert(sizeof(F16) == 2 && sizeof(BF16) == 2 && std::is_trivially_copyable_v<F16> &&
	              std::is_trivially_copyable_v<BF16>);
	static_assert(F16{}.bits() == 0 && BF16{}.bits() == 0);
	static_assert(widen(F16::from_bits(0x3c00)) == 1.f && widen(BF16::from_bits(0x3c00)) == 0x1p-7f);
	static_assert(std::bit_cast<unsigned>(widen(BF16::from_bits(1))) == 0x00010000u);
	static_assert(!std::convertible_to<F16, float> && !std::convertible_to<float, BF16> &&
	              !std::convertible_to<BF16, F16>);
	static_assert(!Sum<BF16, F16> && !Sum<F16, float> && !Sum<linalg::Vec3<F16>, linalg::Vec3<BF16>>);
	static_assert(!AdditiveCoefficient<F16> && !MultiplicativeCoefficient<BF16> && AccumulatesInto<F16, float>);
	static_assert(std::same_as<decltype(widen(linalg::Vec3<BF16, World>{})), linalg::Vec3<float, World>>);
	static_assert(sizeof(linalg::Vec3<F16, World>) == 6);
	static_assert(gpu::pack_half2x16({1.f, -2.f}) == 0xc0003c00u);
	static_assert(gpu::pack_half2x16({65520.f, -65520.f}) == 0xfc007c00u);
	static_assert(gpu::pack_half2x16({65504.f, -0.f}) == 0x80007bffu);
	static_assert(gpu::pack_half2x16({std::bit_cast<float>(0xff800001u), 0x1p-24f}) == 0x00017e00u);
	static_assert(gpu::unpack_half2x16(0xc0003c00u)[1] == -2.f);

	constexpr auto canonical_half(unsigned code) -> unsigned
	{
		return (code & 0x7fffu) > 0x7c00u ? 0x7e00u : code;
	}

	static_assert(narrow<BF16>(std::bit_cast<float>(0x7f800001u)).bits() == 0x7fc0u);
	static_assert(narrow<BF16>(1.f + 0x1p-8f).bits() == 0x3f80u && narrow<F16>(1.f + 0x1p-11f).bits() == 0x3c00u);
	static_assert(try_narrow<F16>(65520.f).error() == NumericError::out_of_range);
	static_assert(try_narrow<BF16>(std::numeric_limits<float>::max()).error() == NumericError::out_of_range);
	static_assert(try_narrow<BF16>(std::numeric_limits<float>::infinity()).error() == NumericError::non_finite);
	constexpr auto tensor_conversion() -> bool
	{
		Tensor<BF16, Shape<2, 3, 4>, World> x;
		x.at({0, 1, 0}) = x.at({1, 0, 0}) = BF16::from_bits(0x4780);
		const auto y = widen(x);
		static_assert(std::same_as<decltype(y), const Tensor<float, Shape<2, 3, 4>, World>>);
		const auto r = try_narrow<F16>(y);
		return y.at({0, 1, 0}) == 65536.f && !r && r.error().index == Index<3>{0, 1, 0};
	}
	static_assert(tensor_conversion());
	template <class T>
	concept Quantizable = requires(T x) { narrow<F16>(x); };
	template <class A, class B>
	concept WideDot = requires(A a, B b) { numeric::dot_wide(a, b); };
	static_assert(!Quantizable<calculus::Jet<float>> && !Quantizable<linalg::Vec3<calculus::Jet<float>>>);
	static_assert(!WideDot<linalg::Vec3<F16>, linalg::Vec3<BF16>>);
	static_assert(!WideDot<linalg::Vec3<F16>, linalg::Vec3<F16, World>>);

	template <CompactCoefficient T>
	auto accumulation() -> bool
	{
		linalg::Vec<T, 4096, World> v;
		for (std::size_t i = 0; i < 4096; ++i)
			v[i] = narrow<T>(1.f);
		static_assert(std::same_as<decltype(numeric::dot_wide(v, v)), float>);
		static_assert(std::same_as<decltype(numeric::sum_wide(v)), float>);
		if (numeric::sum_wide(v) != 4096.f || numeric::dot_wide(v, v) != 4096.f)
			return false;
		linalg::Vec2<T, World> input;
		input[0] = input[1] = narrow<T>(1.f);
		const float half_step = std::same_as<T, F16> ? 0x1p-11f : 0x1p-8f;
		const auto first = numeric::add(widen(input), half_step);
		const auto once = narrow<T>(numeric::add(first, half_step));
		const auto twice = narrow<T>(numeric::add(widen(narrow<T>(first)), half_step));
		return widen(once)[0] == 1.f + 2 * half_step && widen(twice)[0] == 1.f;
	}

	template <CompactCoefficient T>
	auto midpoints() -> bool
	{
		constexpr unsigned infinity = std::same_as<T, F16> ? 0x7c00u : 0x7f80u;
		for (unsigned i = 0; i < infinity; ++i)
		{
			const unsigned e = i >> 10;
			const unsigned mantissa = (i & 1023u) + (e ? 1024u : 0u);
			// Construct midpoints independently of the decoding implementation.
			const unsigned mid =
				std::same_as<T, F16> ?
					std::bit_cast<unsigned>(std::ldexp(float(2 * mantissa + 1), int(e ? e : 1u) - 26)) :
					(i << 16) + 0x8000u;
			for (const unsigned sign : {0u, 0x8000u})
			{
				for (const unsigned word : {mid - 1, mid, mid + 1})
				{
					const auto expected = sign | (i + unsigned(word > mid || (word == mid && (i & 1))));
					const auto x = std::bit_cast<float>(word | (sign << 16));
					const auto result = try_narrow<T>(x);
					if (narrow<T>(x).bits() != expected)
						return false;
					if ((expected & 0x7fffu) == infinity)
					{
						if (result || result.error() != NumericError::out_of_range)
							return false;
					}
					else if (!result || result->bits() != expected)
						return false;
				}
			}
		}
		return true;
	}
} // namespace
auto compact_numbers() -> bool
{
	for (unsigned lo = 0; lo <= 65535; ++lo)
	{
		const unsigned hi = 65535 - lo;
		const auto bits = static_cast<std::uint16_t>(lo);
		const auto a = F16::from_bits(bits);
		const auto b = BF16::from_bits(bits);
		const bool nan = (lo & 0x7fffu) > 0x7f80u;
		if (std::bit_cast<unsigned>(widen(b)) != (nan ? 0x7fc00000u : lo << 16) ||
		    narrow<BF16>(widen(b)).bits() != (nan ? 0x7fc0u : lo) || narrow<F16>(widen(a)).bits() != canonical_half(lo))
			return false;
		if ((lo & 0x7fffu) > 0x7c00u && std::bit_cast<unsigned>(widen(a)) != 0x7fc00000u)
			return false;
		if (std::bit_cast<std::uint16_t>(a) != bits || std::bit_cast<std::uint16_t>(b) != bits || a.bits() != bits ||
		    b.bits() != bits)
			return false;
		if (gpu::pack_half2x16(gpu::unpack_half2x16(lo | (hi << 16))) !=
		    (canonical_half(lo) | (canonical_half(hi) << 16)))
			return false;
	}
	return midpoints<F16>() && midpoints<BF16>() && accumulation<F16>() && accumulation<BF16>();
}
