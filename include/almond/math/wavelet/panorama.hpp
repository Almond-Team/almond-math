#pragma once
#include <array>
#include <cmath>
#include <cstdint>
#include <expected>
#include <numbers>
#include <span>

#include "almond/math/core/numeric_error.hpp"
namespace almond::math::wavelet
{
	enum class Depth
	{
		range,
		axial
	};
	enum class Occlusion
	{
		layers,
		blend
	};
	struct Texel
	{
		double value{}, coverage{};
		std::uint32_t layer{};
	};
	inline auto convert_depth(Texel v, double cosine, Depth from, Depth to) -> std::expected<Texel, NumericError>
	{
		if (!(v.coverage >= 0 && v.coverage <= 1) || from > Depth::axial || to > Depth::axial)
			return std::unexpected(NumericError::invalid_argument);
		if (v.coverage == 0)
			return Texel{};
		if (!(v.value >= 0) || !std::isfinite(v.value))
			return std::unexpected(NumericError::invalid_argument);
		if (from != to)
		{
			if (!(cosine > 0 && cosine <= 1))
				return std::unexpected(NumericError::invalid_argument);
			v.value = from == Depth::range ? v.value * cosine : v.value / cosine;
			if (!std::isfinite(v.value))
				return std::unexpected(NumericError::out_of_range);
		}
		return v;
	}
	struct Layers
	{
		struct Layer
		{
			Texel mean;
			unsigned mask{};
			std::array<double, 4> detail{};
		};
		std::array<Layer, 4> levels{};
		std::array<double, 4> coverage{};
		unsigned count{};
		auto restore() const -> std::array<Texel, 4>
		{
			std::array<Texel, 4> result{};
			for (const auto& l : levels)
				for (unsigned j = 0; j < 4; j++)
					if (l.mask & (1u << j))
						result[j] = {l.mean.value + l.detail[j], coverage[j], l.mean.layer};
			return result;
		}
	};
	/// Weights are unnormalized. Returned coverage is valid mass as a fraction of the full footprint.
	inline auto reduce(const std::array<Texel, 4>& samples, const std::array<double, 4>& weights, Occlusion policy)
		-> std::expected<Layers, NumericError>
	{
		Layers result;
		if (policy > Occlusion::blend)
			return std::unexpected(NumericError::invalid_argument);
		double total = 0;
		for (unsigned i = 0; i < 4; i++)
		{
			auto t = samples[i];
			double w = weights[i];
			if (!std::isfinite(w) || w < 0 || !(t.coverage >= 0 && t.coverage <= 1))
				return std::unexpected(NumericError::invalid_argument);
			total += w;
			w *= t.coverage;
			if (w == 0)
				continue;
			if (!std::isfinite(t.value))
				return std::unexpected(NumericError::non_finite);
			result.coverage[i] = t.coverage;
			auto id = policy == Occlusion::layers ? t.layer : 0u;
			unsigned j = 0;
			while (j < result.count && result.levels[j].mean.layer != id)
				++j;
			if (j == result.count)
				++result.count;
			auto& l = result.levels[j];
			l.mask |= 1u << i;
			l.mean.layer = id;
			l.mean.value += w * t.value;
			l.mean.coverage += w;
		}
		if (!(total > 0 && std::isfinite(total)))
			return std::unexpected(NumericError::zero_weight);
		for (auto& l : result.levels)
			if (l.mask)
			{
				l.mean.value /= l.mean.coverage;
				l.mean.coverage /= total;
				if (!std::isfinite(l.mean.value))
					return std::unexpected(NumericError::out_of_range);
				for (unsigned i = 0; i < 4; i++)
					if (l.mask & (1u << i))
					{
						l.detail[i] = samples[i].value - l.mean.value;
						if (!std::isfinite(l.detail[i]))
							return std::unexpected(NumericError::out_of_range);
					}
			}
		return result;
	}
	struct Panorama
	{
		std::size_t width, height;
		std::span<const Texel> pixels;
		double seam = -std::numbers::pi;
		bool north_first = true;
		auto sample(double longitude, double latitude, Occlusion policy = Occlusion::layers) const
			-> std::expected<Layers, NumericError>
		{
			constexpr auto pi = std::numbers::pi;
			if (!width || !height || width > INT32_MAX || height > INT32_MAX || width * height != pixels.size() ||
			    !std::isfinite(longitude - seam) || !std::isfinite(latitude))
				return std::unexpected(NumericError::invalid_argument);
			double lon = std::remainder(longitude - seam, 2 * pi), lat = std::remainder(latitude, 2 * pi);
			if (std::abs(lat) > pi / 2)
			{
				lon += pi;
				lat = std::copysign(pi - std::abs(lat), lat);
			}
			if (std::abs(lat) == pi / 2)
				lon = 0;
			double y = (.5 + (north_first ? -lat : lat) / pi) * double(height) - .5;
			auto y0 = static_cast<std::int64_t>(std::floor(y));
			double fy = y - std::floor(y);
			std::array<Texel, 4> t{};
			std::array<double, 4> w{};
			for (int dy = 0; dy < 2; dy++)
			{
				auto row = y0 + dy;
				const bool flip = row < 0 || row >= std::int64_t(height);
				auto j = row < 0 ? 0 : row >= std::int64_t(height) ? height - 1 : std::size_t(row);
				double x = (lon / (2 * pi) + (flip ? .5 : 0)) * double(width) - .5;
				auto x0 = static_cast<std::int64_t>(std::floor(x));
				double fx = x - std::floor(x);
				for (int dx = 0; dx < 2; dx++)
				{
					auto u = (x0 + dx) % std::int64_t(width);
					auto i = std::size_t(u < 0 ? u + std::int64_t(width) : u);
					t[2 * dy + dx] = pixels[j * width + i];
					w[2 * dy + dx] = (dy ? fy : 1 - fy) * (dx ? fx : 1 - fx);
				}
			}
			return reduce(t, w, policy);
		}
	};
} // namespace almond::math::wavelet
