#include <algorithm>
#include <array>

#include "almond/math/batch.hpp"
#include "batch_cpu.hpp"
#include "batch_observation.hpp"

namespace almond::math::batch
{
	namespace
	{
		template <bool Trace>
		auto sse_blocks(std::span<const float> input, std::span<float> output, detail::Observation* stats) noexcept
			-> std::size_t
		{
			std::size_t done = 0;
#if defined(_M_X64) || defined(__SSE__) || (defined(_M_IX86_FP) && _M_IX86_FP >= 1)
			constexpr std::size_t width = 4;
			const auto smallest = _mm_set1_ps(std::numeric_limits<float>::min());
			const auto largest = _mm_set1_ps(std::numeric_limits<float>::max());
			while (input.size() - done >= width)
			{
				const auto from = input.subspan(done, width);
				const auto to = output.subspan(done, width);
				const auto value = _mm_loadu_ps(from.data());
				const auto normal = _mm_and_ps(_mm_cmpge_ps(value, smallest), _mm_cmple_ps(value, largest));
				if (_mm_movemask_ps(normal) == 0xF)
				{
					if constexpr (Trace)
						++stats->blocks;
					_mm_storeu_ps(to.data(), _mm_rsqrt_ps(value));
				}
				else
				{
					if constexpr (Trace)
					{
						++stats->mixed;
						stats->scalar += width;
					}
					std::ranges::transform(from, to.begin(), numeric::scalar_detail::native_rsqrt);
				}
				done += width;
			}
#else
			(void)input;
			(void)output;
#endif
			return done;
		}
		template <typename T>
		[[nodiscard]] auto check_ranges(StridedSpan<const T> input, StridedSpan<T> output) noexcept
			-> std::expected<void, BatchError>
		{
			if (input.size() != output.size())
			{
				return std::unexpected(BatchError{BatchErrorKind::size_mismatch});
			}
			const auto source = detail::address_region(input);
			const auto target = detail::address_region(output);
			if (source != target && detail::overlaps(source, target))
			{
				return std::unexpected(BatchError{BatchErrorKind::overlap});
			}
			return {};
		}
	} // namespace

	auto rsqrt_backend(numeric::RsqrtPolicy policy, RsqrtDispatch dispatch) noexcept -> RsqrtBackend
	{
		if (policy == numeric::RsqrtPolicy::precise)
		{
			return RsqrtBackend::precise;
		}
		if (policy == numeric::RsqrtPolicy::portable_estimate || dispatch == RsqrtDispatch::portable_only)
		{
			return RsqrtBackend::portable;
		}
		if (dispatch == RsqrtDispatch::automatic && detail::cpu().avx)
		{
			return RsqrtBackend::avx;
		}
		return numeric::scalar_detail::compiled_sse_rsqrt() ? RsqrtBackend::sse : RsqrtBackend::portable;
	}

	auto detail::observe(StridedSpan<const float> input, StridedSpan<float> output, numeric::RsqrtPolicy policy,
	                     RsqrtDispatch dispatch) noexcept -> Observation
	{
		Observation stats{};
		if (!check_ranges(input, output) || input.empty())
			return stats;
		for (std::size_t i = 0; i < input.size(); ++i)
			if (!numeric::scalar_detail::normal_rsqrt_input(input.at({i})))
				++stats.special;
		const auto path = rsqrt_backend(policy, dispatch);
		if (input.stride() != 1 || output.stride() != 1 || (path != RsqrtBackend::sse && path != RsqrtBackend::avx))
		{
			stats.scalar = input.size();
			(void)rsqrt(input, output, policy, dispatch);
		}
		else
		{
			const std::span in{input.data(), input.size()};
			const std::span out{output.data(), output.size()};
			if (path == RsqrtBackend::avx)
				observe_avx(in, out, stats);
			else
			{
				const auto done = sse_blocks<true>(in, out, &stats);
				stats.scalar += input.size() - done;
				std::ranges::transform(in.subspan(done), out.subspan(done).begin(),
				                       numeric::scalar_detail::native_rsqrt);
			}
		}
		return stats;
	}
	void detail::contiguous_rsqrt(std::span<const float> input, std::span<float> output, RsqrtBackend backend) noexcept
	{
		switch (backend)
		{
			case RsqrtBackend::avx:
				avx_rsqrt(input, output);
				break;
			case RsqrtBackend::sse:
				{
					const auto done = sse_blocks<false>(input, output, nullptr);
					std::ranges::transform(input.subspan(done), output.subspan(done).begin(),
					                       numeric::scalar_detail::native_rsqrt);
					break;
				}
			case RsqrtBackend::portable:
				std::ranges::transform(input, output.begin(), numeric::scalar_detail::portable_rsqrt<float>);
				break;
			case RsqrtBackend::precise:
				std::ranges::transform(input, output.begin(), numeric::scalar_detail::reciprocal_sqrt<float>);
				break;
		}
	}

	auto rsqrt(StridedSpan<const float> input, StridedSpan<float> output, numeric::RsqrtPolicy policy,
	           RsqrtDispatch dispatch) noexcept -> std::expected<void, BatchError>
	{
		const auto valid = check_ranges(input, output);
		if (!valid || input.empty())
		{
			return valid;
		}
		const auto backend = rsqrt_backend(policy, dispatch);
		if (input.stride() == 1 && output.stride() == 1)
		{
			detail::contiguous_rsqrt(std::span{input.data(), input.size()}, std::span{output.data(), output.size()},
			                         backend);
		}
		else
		{
			auto selected = numeric::scalar_detail::reciprocal_sqrt<float>;
			switch (backend)
			{
				case RsqrtBackend::portable:
					selected = numeric::scalar_detail::portable_rsqrt<float>;
					break;
				case RsqrtBackend::sse:
				case RsqrtBackend::avx:
					selected = numeric::scalar_detail::native_rsqrt;
					break;
				case RsqrtBackend::precise:
					break;
			}
			for (std::size_t i = 0; i < input.size(); ++i)
			{
				output.at({i}) = selected(input.at({i}));
			}
		}
		return {};
	}

	auto rsqrt(StridedSpan<const double> input, StridedSpan<double> output) noexcept -> std::expected<void, BatchError>
	{
		const auto valid = check_ranges(input, output);
		if (!valid)
		{
			return valid;
		}
		for (std::size_t i = 0; i < input.size(); ++i)
		{
			output.at({i}) = numeric::rsqrt(input.at({i}));
		}
		return {};
	}

	template <almond::math::detail::SupportedCoefficient T>
	auto select(StridedSpan<const bool> mask, StridedSpan<const T> yes, StridedSpan<const T> no,
	            StridedSpan<T> output) noexcept -> std::expected<void, BatchError>
	{
		const auto valid_yes = check_ranges(yes, output);
		const auto valid_no = check_ranges(no, output);
		if (!valid_yes || !valid_no)
		{
			return !valid_yes ? valid_yes : valid_no;
		}
		if (mask.size() != output.size())
		{
			return std::unexpected(BatchError{BatchErrorKind::size_mismatch});
		}
		if (detail::overlaps(detail::address_region(mask), detail::address_region(output)))
		{
			return std::unexpected(BatchError{BatchErrorKind::overlap});
		}
		for (std::size_t i = 0; i < output.size(); ++i)
		{
			output.at({i}) = mask.at({i}) ? yes.at({i}) : no.at({i});
		}
		return {};
	}

	template auto select(StridedSpan<const bool>, StridedSpan<const float>, StridedSpan<const float>,
	                     StridedSpan<float>) noexcept -> std::expected<void, BatchError>;
	template auto select(StridedSpan<const bool>, StridedSpan<const double>, StridedSpan<const double>,
	                     StridedSpan<double>) noexcept -> std::expected<void, BatchError>;
} // namespace almond::math::batch
