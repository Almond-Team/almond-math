#include <numbers>

#include "almond/math/spectral/fft/dct.hpp"
namespace almond::math::spectral
{
	template <Precision T>
	auto CosinePlan<T>::make(std::size_t n, Cosine kind, std::pmr::memory_resource& memory)
		-> std::expected<CosinePlan, NumericError>
	{
		if (!n || kind < Cosine::type_i || kind > Cosine::type_iii || (kind == Cosine::type_i && n < 2))
			return std::unexpected(NumericError::invalid_argument);
		constexpr auto limit = std::numeric_limits<std::ptrdiff_t>::max() / sizeof(C);
		if (n > limit / 4)
			return std::unexpected(NumericError::out_of_range);
		const auto length = 2 * (kind == Cosine::type_i ? n - 1 : n);
		const auto dir = kind == Cosine::type_iii ? Direction::inverse : Direction::forward;
		auto plan =
			Plan<T>::make(length, {Transform::c2c, dir, Normalization::none}, (limit - 2 * length) * sizeof(C), memory);
		if (!plan)
			return std::unexpected(plan.error());
		CosinePlan p{n, length, kind, std::move(*plan), memory};
		if (kind != Cosine::type_i)
		{
			try
			{
				p.phase_.resize(n);
			}
			catch (const std::bad_alloc&)
			{
				return std::unexpected(NumericError::unavailable);
			}
			for (std::size_t i = 0; i < n; i++)
			{
				const double theta = std::numbers::pi * double(i) / double(length);
				p.phase_[i] = {T(std::cos(theta)), T(std::sin(theta))};
			}
		}
		return p;
	}
	template <Precision T>
	auto CosinePlan<T>::execute(std::span<const T> x, std::span<T> y, std::span<C> scratch) const noexcept
		-> std::expected<void, NumericError>
	{
		if (x.size() != n_ || y.size() != n_ || scratch.size() < scratch_size())
			return std::unexpected(NumericError::out_of_range);
		auto input = StridedSpan<const T>::make(x, n_, 1);
		auto output = StridedSpan<T>::make(y, n_, 1);
		if (!input || !output ||
		    !storage::validate_buffers(*input, *output, storage::Placement::allow_exact, workspace(),
		                               std::as_writable_bytes(scratch)))
			return std::unexpected(NumericError::invalid_argument);
		auto a = scratch.first(length_), b = scratch.subspan(length_, length_);
		if (kind_ == Cosine::type_iii)
		{
			a[0] = C{x[0]};
			a[n_] = C{};
			for (std::size_t k = 1; k < n_; k++)
			{
				a[k] = phase_[k] * x[k];
				a[length_ - k] = numbers::conjugate(a[k]);
			}
		}
		else
		{
			for (std::size_t k = 0; k < n_; k++)
				a[k] = C{x[k]};
			for (std::size_t k = n_; k < length_; k++)
				a[k] = C{x[length_ - k - (kind_ == Cosine::type_ii ? 1 : 0)]};
		}
		auto ok = plan_.execute(a, b, scratch.subspan(2 * length_));
		if (!ok)
			return ok;
		if (kind_ == Cosine::type_ii)
			for (std::size_t k = 0; k < n_; k++)
			{
				b[k] = b[k] * numbers::conjugate(phase_[k]);
				if (!std::isfinite(b[k].real))
					return std::unexpected(NumericError::out_of_range);
			}
		for (std::size_t k = 0; k < n_; k++)
			y[k] = b[k].real;
		return {};
	}
	template class CosinePlan<float>;
	template class CosinePlan<double>;
} // namespace almond::math::spectral
