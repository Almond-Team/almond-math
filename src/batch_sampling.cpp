#include "almond/math/batch/sampling.hpp"
namespace almond::math::batch
{
	namespace
	{
		template <class A, class B, class F>
		auto convert(StridedSpan<const A> input, StridedSpan<B> output, F transform) noexcept -> BatchResult
		{
			if (input.size() != output.size())
				return std::unexpected(BatchError{BatchErrorKind::size_mismatch});
			if (detail::overlaps(detail::address_region(input), detail::address_region(output)))
				return std::unexpected(BatchError{BatchErrorKind::overlap});
			for (std::size_t i = 0; i < input.size(); ++i)
				output[i] = transform(input[i]);
			return {};
		}
		template <polynomial::Fusion Mode>
		void evaluate(std::span<const float> c, StridedSpan<const float> x, StridedSpan<float> y, StridedSpan<float> dy,
		              StridedSpan<SampleStatus> status) noexcept
		{
			constexpr std::size_t width = 32;
			std::array<float, width> v{}, d{}, u{};
			for (std::size_t base = 0; base < x.size();)
			{
				auto n = std::min(width, x.size() - base);
				for (std::size_t i = 0; i < n; ++i)
				{
					u[i] = x[base + i];
					v[i] = c.back();
					d[i] = 0;
				}
				for (auto k = c.size() - 1; k > 0; --k)
				{
					const auto b = c[k - 1];
					for (std::size_t i = 0; i < n; ++i)
					{
						d[i] = polynomial::algebra::step<Mode>(d[i], u[i], v[i]);
						v[i] = polynomial::algebra::step<Mode>(v[i], u[i], b);
					}
				}
				for (std::size_t i = 0; i < n; ++i)
				{
					if (!std::isfinite(v[i]) || !std::isfinite(d[i]) || !std::isfinite(u[i]))
						status[base + i] = NumericError::non_finite;
					else
					{
						y[base + i] = v[i];
						dy[base + i] = d[i];
						status[base + i].reset();
					}
				}
				base += n;
			}
		}
	} // namespace
	template <numbers::CompactCoefficient T>
	auto widen(StridedSpan<const T> input, StridedSpan<float> output) noexcept -> BatchResult
	{
		return convert(input, output,
		               [](T v)
		               {
						   return numbers::widen(v);
					   });
	}
	template <numbers::CompactCoefficient T>
	auto narrow(StridedSpan<const float> input, StridedSpan<T> output) noexcept -> BatchResult
	{
		return convert(input, output,
		               [](float v)
		               {
						   return numbers::narrow<T>(v);
					   });
	}
	template auto widen(StridedSpan<const numbers::F16>, StridedSpan<float>) noexcept -> BatchResult;
	template auto widen(StridedSpan<const numbers::BF16>, StridedSpan<float>) noexcept -> BatchResult;
	template auto narrow(StridedSpan<const float>, StridedSpan<numbers::F16>) noexcept -> BatchResult;
	template auto narrow(StridedSpan<const float>, StridedSpan<numbers::BF16>) noexcept -> BatchResult;
	auto polynomial_values(std::span<const float> c, StridedSpan<const float> x, StridedSpan<float> y,
	                       StridedSpan<float> dy, StridedSpan<SampleStatus> status, polynomial::Fusion mode) noexcept
		-> BatchResult
	{
		if (c.empty() || x.size() != y.size() || dy.size() != x.size() || status.size() != x.size())
			return std::unexpected(BatchError{BatchErrorKind::size_mismatch});
		const std::array outputs{detail::address_region(y), detail::address_region(dy), detail::address_region(status)};
		auto coeff = detail::address_region(*StridedSpan<const float>::make(c, c.size()));
		for (std::size_t k = 0; k < outputs.size(); ++k)
		{
			if (detail::overlaps(outputs[k], detail::address_region(x)) || detail::overlaps(outputs[k], coeff))
				return std::unexpected(BatchError{BatchErrorKind::overlap});
			for (std::size_t j = 0; j < k; ++j)
				if (detail::overlaps(outputs[k], outputs[j]))
					return std::unexpected(BatchError{BatchErrorKind::overlap});
		}
		if (mode == polynomial::Fusion::fused)
			evaluate<polynomial::Fusion::fused>(c, x, y, dy, status);
		else
			evaluate<polynomial::Fusion::ordinary>(c, x, y, dy, status);
		return {};
	}
} // namespace almond::math::batch
