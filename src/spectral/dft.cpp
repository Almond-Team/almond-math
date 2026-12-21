#include <numbers>

#include "almond/math/spectral/fft/dft.hpp"
namespace almond::math::spectral
{
	template <Precision T>
	auto dft(std::span<const numbers::Complex<T>> x, std::span<numbers::Complex<T>> y, Direction direction,
	         Normalization normalization) noexcept -> std::expected<void, NumericError>
	{
		using namespace storage::detail;
		const auto n = x.size();
		if (!n || n != y.size() ||
		    intersects({address(x.data()), 0, x.size_bytes(), 1}, {address(y.data()), 0, y.size_bytes(), 1}) ||
		    (direction != Direction::forward && direction != Direction::inverse) ||
		    normalization < Normalization::backward || normalization > Normalization::none)
			return std::unexpected(NumericError::invalid_argument);
		for (auto v : x)
		{
			if (!std::isfinite(v.real) || !std::isfinite(v.imaginary))
				return std::unexpected(NumericError::non_finite);
			if (std::max(std::abs(v.real), std::abs(v.imaginary)) > std::numeric_limits<T>::max() / (4. * double(n)))
				return std::unexpected(NumericError::out_of_range);
		}
		const auto scale = normalization_factor({Transform::c2c, direction, normalization}, n);
		const auto step =
			(direction == Direction::forward ? -2 : 2) * std::numbers::pi_v<long double> / static_cast<long double>(n);
		for (std::size_t k = 0; k < n; k++)
		{
			long double re = 0, im = 0;
			std::size_t phase = 0;
			for (auto z : x)
			{
				const auto theta = step * static_cast<long double>(phase);
				const auto a = std::cos(theta), b = std::sin(theta);
				re += a * z.real - b * z.imaginary;
				im += b * z.real + a * z.imaginary;
				phase = phase >= n - k ? phase - (n - k) : phase + k;
			}
			y[k] = {T(scale * re), T(scale * im)};
		}
		return {};
	}
	template auto dft<float>(std::span<const numbers::Complex<float>>, std::span<numbers::Complex<float>>, Direction,
	                         Normalization) noexcept -> std::expected<void, NumericError>;
	template auto dft<double>(std::span<const numbers::Complex<double>>, std::span<numbers::Complex<double>>, Direction,
	                          Normalization) noexcept -> std::expected<void, NumericError>;
} // namespace almond::math::spectral
