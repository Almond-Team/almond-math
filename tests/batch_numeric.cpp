#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

#include "almond/math/batch/numeric.hpp"
#include "runtime_cases.hpp"

namespace
{
	namespace math = almond::math;
	namespace batch = math::batch;
	namespace num = math::numeric;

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
	if (!native_backends() || !public_batches())
	{
		std::fputs("Native reciprocal square root paths failed.\n", stderr);
		return false;
	}
	return true;
}
