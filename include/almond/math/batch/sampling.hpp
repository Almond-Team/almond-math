#pragma once
#include "almond/math/batch/detail/kernel.hpp"
#include "almond/math/numbers/compact.hpp"
#include "almond/math/polynomial/evaluate.hpp"
namespace almond::math::batch
{
	namespace detail
	{
		template <typename T>
		[[nodiscard]] auto address_region(StridedSpan<T> span) noexcept -> MemoryRegion
		{
			if (span.empty())
			{
				return {};
			}
			// The span factory checked these element positions. A single item never advances its stride.
			// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast)
			return {reinterpret_cast<std::uintptr_t>(span.data()), span.size() == 1 ? 0 : span.stride() * sizeof(T),
			        sizeof(T), span.size()};
		}
	} // namespace detail
	using BatchResult = std::expected<void, BatchError>;
	using SampleStatus = std::optional<NumericError>;
	template <numbers::CompactCoefficient T>
	[[nodiscard]] auto widen(StridedSpan<const T> input, StridedSpan<float> output) noexcept -> BatchResult;
	template <numbers::CompactCoefficient T>
	[[nodiscard]] auto narrow(StridedSpan<const float> input, StridedSpan<T> output) noexcept -> BatchResult;
	template <numbers::CompactCoefficient T, class F>
	[[nodiscard]] auto transform_compact(StridedSpan<const T> input, StridedSpan<T> output, F transform) -> BatchResult
	{
		if (input.size() != output.size())
			return std::unexpected(BatchError{BatchErrorKind::size_mismatch});
		auto src = detail::address_region(input), dst = detail::address_region(output);
		if (src != dst && detail::overlaps(src, dst))
			return std::unexpected(BatchError{BatchErrorKind::overlap});
		for (std::size_t i = 0; i < input.size(); ++i)
			output[i] = numbers::narrow<T>(float(transform(numbers::widen(input[i]))));
		return {};
	}
	[[nodiscard]] auto polynomial_values(std::span<const float> coefficients, StridedSpan<const float> arguments,
	                                     StridedSpan<float> values, StridedSpan<float> derivatives,
	                                     StridedSpan<SampleStatus> status,
	                                     polynomial::Fusion mode = polynomial::Fusion::ordinary) noexcept
		-> BatchResult;
	// A strided channel per coordinate supports interleaved scalars and separate arrays.
	template <class T, std::size_t N, class F>
	[[nodiscard]] auto sample(const std::array<StridedSpan<const T>, N>& coordinates, StridedSpan<T> output,
	                          StridedSpan<SampleStatus> status, const F& prepared) -> BatchResult
	{
		auto dst = detail::address_region(output), flags = detail::address_region(status);
		if (output.size() != status.size())
			return std::unexpected(BatchError{BatchErrorKind::size_mismatch});
		if (detail::overlaps(dst, flags))
			return std::unexpected(BatchError{BatchErrorKind::overlap});
		for (auto channel : coordinates)
		{
			if (channel.size() != output.size())
				return std::unexpected(BatchError{BatchErrorKind::size_mismatch});
			auto src = detail::address_region(channel);
			if (detail::overlaps(src, dst) || detail::overlaps(src, flags))
				return std::unexpected(BatchError{BatchErrorKind::overlap});
		}
		for (std::size_t i = 0; i < output.size(); ++i)
		{
			std::array<T, N> point{};
			for (std::size_t k = 0; k < N; ++k)
				point[k] = coordinates[k][i];
			auto result = prepared(point);
			if (!result)
				status[i] = result.error();
			else if (!std::isfinite(*result))
				status[i] = NumericError::non_finite;
			else
			{
				output[i] = *result;
				status[i].reset();
			}
		}
		return {};
	}
} // namespace almond::math::batch
