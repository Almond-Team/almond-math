#pragma once
#include <numbers>

#include "almond/math/ga/ega3.hpp"
#include "almond/math/spectral/fft/plan.hpp"
namespace almond::math::experimental::clifford
{
	using Value = ga::Multivector<ga::Ega3<>, double>;
	using Pair = numbers::Complex<double>;
	using Channels = std::array<Pair, 4>;
	using Image = std::vector<Value>;
	inline constexpr auto pack(const Value& v) noexcept -> Channels
	{
		return {Pair{v[0], v[7]}, Pair{v[1], v[6]}, Pair{v[2], -v[5]}, Pair{v[4], v[3]}};
	}
	template <std::size_t... Blades>
	inline constexpr auto pack(const ga::SparseMV<ga::Ega3<>, double, Blades...>& v) noexcept -> Channels
	{
		return pack(ga::to_dense(v));
	}
	inline constexpr auto unpack(const Channels& c) noexcept -> Value
	{
		Value v;
		v[0] = c[0].real;
		v[7] = c[0].imaginary;
		v[1] = c[1].real;
		v[6] = c[1].imaginary;
		v[2] = c[2].real;
		v[5] = -c[2].imaginary;
		v[4] = c[3].real;
		v[3] = c[3].imaginary;
		return v;
	}
	enum class Nyquist
	{
		zero,
		negative
	};
	struct Derivative
	{
		std::size_t axis;
		double period;
		Nyquist nyquist;
	};
	/// Dense x-fastest input. A line is an image of height one.
	class Plan
	{
		using FFT = spectral::Plan<double, 3>;
		std::size_t w_, h_;
		spectral::Options options_;
		FFT fft_;
		Plan(std::size_t w, std::size_t h, spectral::Options opt, FFT fft)
			: w_(w), h_(h), options_(opt), fft_(std::move(fft))
		{}

	public:
		static auto make(std::size_t width, std::size_t height = 1,
		                 spectral::Direction direction = spectral::Direction::forward,
		                 spectral::Normalization norm = spectral::Normalization::backward)
			-> std::expected<Plan, NumericError>
		{
			spectral::Options opt{spectral::Transform::c2c, direction, norm};
			auto layout = spectral::Layout<double, 3>::make({width, height, 4}, Index<2>{0, 1}, opt);
			if (!layout)
				return std::unexpected(layout.error());
			auto fft = FFT::make(*layout);
			if (!fft)
				return std::unexpected(fft.error());
			return Plan{width, height, opt, std::move(*fft)};
		}
		auto size() const
		{
			return w_ * h_;
		}
		auto scratch_size() const
		{
			return fft_.scratch_size() + 8 * size();
		}
		auto direct(std::span<const Value> x) const -> std::expected<Image, NumericError>
		{
			if (x.size() != size())
				return std::unexpected(NumericError::invalid_argument);
			Image y(size());
			auto sign = options_.direction == spectral::Direction::forward ? -1. : 1.;
			double scale = spectral::normalization_factor(options_, size());
			for (std::size_t i = 0; i < size(); ++i)
				for (std::size_t j = 0; j < size(); ++j)
				{
					double phase =
						sign * 2 * std::numbers::pi *
						(double(i % w_) * double(j % w_) / double(w_) + double(i / w_) * double(j / w_) / double(h_));
					Value kernel{};
					kernel[0] = std::cos(phase);
					kernel[7] = std::sin(phase);
					auto term = ga::geometric_product(x[j], kernel);
					for (unsigned k = 0; k < 8; k++)
						y[i][k] += term[k] * scale;
				}
			for (auto& v : y)
				if (!almond::math::detail::finite(v))
					return std::unexpected(NumericError::non_finite);
			return y;
		}
		auto execute(std::span<const Value> x, std::span<Value> y, std::span<Pair> scratch,
		             std::optional<Derivative> derivative = {}) const -> std::expected<void, NumericError>
		{
			const auto n = size();
			if (x.size() != n || y.size() != n || scratch.size() < scratch_size())
				return std::unexpected(NumericError::invalid_argument);
			if (derivative && (options_.direction != spectral::Direction::forward || derivative->axis > 1 ||
			                   !(derivative->period > 0 && std::isfinite(derivative->period)) ||
			                   derivative->nyquist > Nyquist::negative))
				return std::unexpected(NumericError::invalid_argument);
			auto in = scratch.first(4 * n), out = scratch.subspan(4 * n, 4 * n);
			for (std::size_t i = 0; i < n; ++i)
			{
				auto c = pack(x[i]);
				for (unsigned k = 0; k < 4; k++)
					in[k * n + i] = c[k];
			}
			Index<3> shape{w_, h_, 4}, stride{1, w_, n};
			auto src = TensorView<const Pair, 3>::make(std::span<const Pair>(in), shape, stride);
			auto dst = TensorView<Pair, 3>::make(out, shape, stride);
			if (!src || !dst)
				return std::unexpected(NumericError::invalid_argument);
			auto ok = fft_.execute(*src, *dst, scratch.subspan(8 * n));
			if (!ok)
				return ok;
			for (std::size_t i = 0; i < n; i++)
			{
				Channels c;
				for (unsigned k = 0; k < 4; k++)
					c[k] = out[k * n + i];
				if (derivative)
				{
					auto j = derivative->axis ? i / w_ : i % w_, length = derivative->axis ? h_ : w_;
					double f = 2 * j < length ? double(j) : double(j) - double(length);
					if (2 * j == length && derivative->nyquist == Nyquist::zero)
						f = 0;
					double omega = 2 * std::numbers::pi * f / derivative->period;
					for (auto& z : c)
						z = Pair{-omega * z.imaginary, omega * z.real};
				}
				y[i] = unpack(c);
				if (!almond::math::detail::finite(y[i]))
					return std::unexpected(NumericError::non_finite);
			}
			return {};
		}
	};
} // namespace almond::math::experimental::clifford
