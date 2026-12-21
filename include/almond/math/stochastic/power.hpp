#pragma once
#include <numbers>

#include "almond/math/spectral/fft/plan.hpp"
#include "almond/math/stochastic/points.hpp"
namespace almond::math::stochastic
{
	enum class Taper
	{
		box,
		hann
	};
	struct Power
	{
		std::vector<double> grid, radial;
		std::vector<std::size_t> modes;
		std::size_t workspace{};
	};
	/// Square field, square cells. Radial bins are one reciprocal box width.
	inline auto power(Box box, std::span<const Point> points, std::size_t n, Taper taper)
		-> std::expected<Power, NumericError>
	{
		using C = numbers::Complex<double>;
		if (!box.valid() || box.width != box.height || n < 2 || points.empty() || taper > Taper::hann)
			return std::unexpected(NumericError::invalid_argument);
		const std::array<std::size_t, 2> shape{n, n}, stride{1, n}, axes{0, 1};
		auto layout = spectral::Layout<double, 2>::make(shape, axes);
		if (!layout)
			return std::unexpected(layout.error());
		auto fft = spectral::Plan<double, 2>::make(*layout);
		if (!fft)
			return std::unexpected(fft.error());
		std::vector<C> input(n * n), out(n * n), work(fft->scratch_size());
		auto bin = [&](double v)
		{
			return std::min(n - 1, std::size_t(v / box.width * double(n)));
		};
		for (auto p : points)
		{
			if (!box.contains(p))
				return std::unexpected(NumericError::invalid_argument);
			input[bin(p[0]) + n * bin(p[1])].real += 1;
		}
		auto w = [&](std::size_t i)
		{
			return taper == Taper::box ? 1. : .5 - .5 * std::cos(2 * std::numbers::pi * (double(i) + .5) / double(n));
		};
		double total = 0, weighted = 0, energy = 0;
		for (std::size_t i = 0; i < n * n; i++)
		{
			double weight = w(i % n) * w(i / n);
			total += weight;
			weighted += weight * input[i].real;
			energy += weight * weight;
		}
		for (std::size_t i = 0; i < n * n; i++)
			input[i].real = (input[i].real - weighted / total) * w(i % n) * w(i / n);
		auto ok = fft->execute(TensorView<const C, 2>::make(std::span<const C>(input), shape, stride).value(),
		                       TensorView<C, 2>::make(std::span(out), shape, stride).value(), work);
		if (!ok)
			return std::unexpected(ok.error());
		Power p;
		p.grid.resize(n * n);
		p.radial.resize(n);
		p.modes.resize(n);
		p.workspace = (work.size() + input.size() + out.size()) * sizeof(C);
		auto freq = [&](std::size_t i)
		{
			return double(std::min(i, n - i));
		};
		for (std::size_t i = 1; i < n * n; i++)
		{
			auto j = std::size_t(std::hypot(freq(i % n), freq(i / n)));
			auto z = out[i];
			p.grid[i] =
				(z.real * z.real + z.imaginary * z.imaginary) * double(n * n) / (energy * double(points.size()));
			p.radial[j] += p.grid[i];
			++p.modes[j];
		}
		for (std::size_t j = 1; j < n; j++)
			if (p.modes[j])
				p.radial[j] /= double(p.modes[j]);
		return p;
	}
} // namespace almond::math::stochastic
