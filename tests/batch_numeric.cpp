#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "../src/batch_cpu.hpp"
#include "almond/math/batch.hpp"
#include "runtime_cases.hpp"

namespace
{
	namespace math = almond::math;
	namespace batch = math::batch;
	namespace num = math::numeric;
	static_assert(!batch::detail::decode(~0U, ~0U, ~0U, 2).avx);
	static_assert(!batch::detail::decode(~(1U << 27), ~0U, ~0U, 6).avx);
	static_assert(!batch::detail::decode(~0U, 0, ~0U, 6).avx2);
	static_assert(!batch::detail::decode(~(1U << 12), ~0U, ~0U, 6).fma);
	static_assert(!batch::detail::decode(~0U, ~256U, ~0U, 6).wide_profile());
	static_assert(batch::detail::decode(~0U, ~0U, ~0U, 6).wide_profile());

	auto expected_estimate(float value, float actual) -> bool
	{
		const auto reference = num::rsqrt(value);
		if (!num::scalar_detail::normal_rsqrt_input(value))
		{
			return std::isnan(reference) ? std::isnan(actual) :
			                               reference == actual && std::signbit(reference) == std::signbit(actual);
		}
		return std::abs(static_cast<double>(actual) * std::sqrt(static_cast<double>(value)) - 1.0) <= 0.002;
	}

	template <class T>
	auto numerical_edges() -> bool
	{
		constexpr auto inf = std::numeric_limits<T>::infinity();
		constexpr auto nan = std::numeric_limits<T>::quiet_NaN();
		constexpr std::array special{
			T{}, -T{}, inf, -inf, T{-1}, nan, std::numeric_limits<T>::denorm_min(), std::numeric_limits<T>::max()};
		constexpr std::size_t n = 17;
		using Read = math::StridedSpan<const T>;
		using Write = math::StridedSpan<T>;
		std::array<T, n + 1> values{}, rhs{}, output{};
		std::array<bool, n> flags{};
		const auto src = *Read::make(std::span<const T>{values}, n);
		const auto other = *Read::make(std::span<const T>{rhs}, n);
		const auto dest = *Write::make(std::span{output}, n);
		const auto alias = *Write::make(std::span{values}, n);
		const auto mask = *math::StridedSpan<const bool>::make(std::span<const bool>{flags}, n);
		for (const T exception : special)
			for (std::size_t position = 0; position < n; ++position)
			{
				values.fill(T{3});
				values.at(position) = exception;
				if (!batch::rsqrt(src, dest))
					return false;
				for (std::size_t i = 0; i < n; ++i)
				{
					const auto expected = T{1} / std::sqrt(values.at(i)), v = output.at(i);
					if (std::isnan(expected) ? !std::isnan(v) :
					                           v != expected || std::signbit(v) != std::signbit(expected))
						return false;
				}
				if constexpr (std::same_as<T, float>)
				{
					for (const auto mode : {batch::RsqrtDispatch::automatic, batch::RsqrtDispatch::portable_only,
					                        batch::RsqrtDispatch::sse_only})
					{
						const auto original = values;
						if (!batch::rsqrt(src, alias, num::RsqrtPolicy::native_estimate, mode))
							return false;
						for (std::size_t i = 0; i < n; ++i)
							if (!expected_estimate(original.at(i), values.at(i)))
								return false;
						values = original;
					}
				}
			}
		using Bits = std::conditional_t<sizeof(T) == 4, std::uint32_t, std::uint64_t>;
		for (std::size_t i = 0; i < n; ++i)
		{
			flags.at(i) = i % 2 == 0;
			values.at(i) = i % 4 < 2 ? -T{} : std::bit_cast<T>(std::bit_cast<Bits>(nan) | Bits{1});
			rhs.at(i) = i % 4 < 2 ? T{} : std::bit_cast<T>(std::bit_cast<Bits>(nan) | Bits{7});
		}
		const auto yes = values, no = rhs;
		for (const auto mode : {0, 1, 2, 3})
		{
			values = yes;
			rhs = no;
			const auto to = mode == 0 ? dest : mode == 2 ? *Write::make(std::span{rhs}, n) : alias;
			if (!batch::select(mask, src, mode == 3 ? src : other, to))
				return false;
			for (std::size_t i = 0; i < n; ++i)
			{
				const T expected = flags.at(i) || mode == 3 ? yes.at(i) : no.at(i);
				if (std::bit_cast<Bits>(to.at({i})) != std::bit_cast<Bits>(expected))
					return false;
			}
		}
		const auto shifted = *Read::make(std::span<const T>{values}.subspan(1), n);
		const auto before = std::bit_cast<std::array<Bits, n + 1>>(values);
		const auto conflict = batch::select(mask, src, shifted, alias);
		const auto region = batch::detail::address_region(alias);
		const batch::detail::MemoryRegion mask_region{region.address + sizeof(T) - 1, 1, sizeof(bool), n};
		return !conflict && conflict.error().kind == batch::BatchErrorKind::overlap &&
		       before == std::bit_cast<std::array<Bits, n + 1>>(values) && batch::detail::overlaps(mask_region, region);
	}

	auto native_backends() -> bool
	{
		constexpr auto inf = std::numeric_limits<float>::infinity();
		constexpr std::array dispatches{batch::RsqrtDispatch::automatic, batch::RsqrtDispatch::portable_only,
		                                batch::RsqrtDispatch::sse_only};
		constexpr auto policy = num::RsqrtPolicy::native_estimate;
		std::array<float, 257> input{};
		std::array<float, 257> output{};
		for (std::size_t i = 0; i < input.size(); ++i)
		{
			const auto exponent = static_cast<std::uint32_t>((i % 254) + 1);
			input.at(i) = std::bit_cast<float>((exponent << 23U) | std::uint32_t{0x3984E9U});
		}
		input.at(248) = 0.0F;
		input.at(249) = -0.0F;
		input.at(250) = -1.0F;
		input.at(251) = inf;
		input.at(252) = -inf;
		input.at(253) = std::numeric_limits<float>::quiet_NaN();
		input.at(254) = std::numeric_limits<float>::denorm_min();
		input.at(255) = std::numeric_limits<float>::max();
		for (const auto dispatch : dispatches)
		{
			const auto backend = batch::rsqrt_backend(policy, dispatch);
			if (dispatch == batch::RsqrtDispatch::portable_only && backend != batch::RsqrtBackend::portable)
			{
				return false;
			}
			batch::detail::contiguous_rsqrt(input, output, backend);
			for (std::size_t i = 0; i < input.size(); ++i)
			{
				if (!expected_estimate(input.at(i), output.at(i)) ||
				    !expected_estimate(input.at(i), num::rsqrt(input.at(i), policy)))
				{
					return false;
				}
			}
		}
		return true;
	}
	auto public_batches() -> bool
	{
		constexpr std::array<std::size_t, 4> lengths{0, 1, 257, 65536};
		for (const auto count : lengths)
		{
			std::vector<float> buffer(count * 2, -123.0F);
			std::vector<float> destination(count * 2, -456.0F);
			for (std::size_t i = 0; i < count; ++i)
			{
				buffer.at(i * 2) = 0.125F + static_cast<float>(i % 23);
			}
			const auto input = *math::StridedSpan<const float>::make(std::span<const float>{buffer}, count, 2);
			const auto output = *math::StridedSpan<float>::make(std::span{destination}, count, 2);
			const auto in_place = *math::StridedSpan<float>::make(std::span{buffer}, count, 2);
			const auto policy = num::RsqrtPolicy::native_estimate;
			if (!batch::rsqrt(input, output, policy) || !batch::rsqrt(input, in_place, policy))
			{
				return false;
			}
			for (std::size_t i = 0; i < count; ++i)
			{
				if (!expected_estimate(0.125F + static_cast<float>(i % 23), output.at({i})) ||
				    output.at({i}) != in_place.at({i}) || destination.at(i * 2 + 1) != -456.0F ||
				    buffer.at(i * 2 + 1) != -123.0F)
				{
					return false;
				}
			}
		}
		std::array values{1.0, 4.0, 9.0, 16.0};
		const auto before = values;
		const auto source = *math::StridedSpan<const double>::make(std::span<const double>{values}, 3);
		const auto overlap = *math::StridedSpan<double>::make(std::span{values}.subspan<1>(), 3);
		const auto short_output = *math::StridedSpan<double>::make(std::span{values}, 2);
		const auto rejected = batch::rsqrt(source, overlap);
		const auto mismatch = batch::rsqrt(source, short_output);
		if (rejected || rejected.error().kind != batch::BatchErrorKind::overlap || mismatch ||
		    mismatch.error().kind != batch::BatchErrorKind::size_mismatch || values != before)
		{
			return false;
		}
		const std::array mask_values{true, false, true};
		const auto mask = *math::StridedSpan<const bool>::make(std::span{mask_values}, 3);
		const std::array fallback{-0.0, -0.0, -0.0};
		const auto no = *math::StridedSpan<const double>::make(std::span{fallback}, 3);
		const auto in_place = *math::StridedSpan<double>::make(std::span{values}, 3);
		return batch::select(mask, source, no, in_place) && values.at(0) == 1.0 && std::signbit(values.at(1)) &&
		       values.at(2) == 9.0 && values.at(3) == 16.0;
	}
} // namespace

auto almond::math::tests::batch_numeric() -> bool
{
	if (!native_backends() || !public_batches() || !numerical_edges<float>() || !numerical_edges<double>())
	{
		std::fputs("Native reciprocal square root paths failed.\n", stderr);
		return false;
	}
	return true;
}
