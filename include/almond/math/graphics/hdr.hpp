#pragma once

#include <array>

#include "almond/math/graphics/color.hpp"

namespace almond::math::graphics
{
	enum class Gamut
	{
		reject,
		clamp
	};
	enum class Tone
	{
		reinhard,
		aces_fitted
	};

	template <detail::SupportedCoefficient T = float>
	struct HdrRgb
	{
		linalg::Vec3<T> rgb;
	};
	template <detail::SupportedCoefficient T = float>
	struct Oklab
	{
		linalg::Vec3<T> lab;
	};

	namespace color_detail
	{
		template <typename T>
		auto transform(const linalg::Vec3<T>& v, const std::array<double, 9>& m) -> linalg::Vec3<T>
		{
			linalg::Vec3<T> r;
			for (std::size_t row = 0; row < 3; ++row)
				for (std::size_t col = 0; col < 3; ++col)
					r.at({row}) += static_cast<T>(m.at(row * 3 + col)) * v.at({col});
			return r;
		}
	} // namespace color_detail
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto bounded_color(HdrRgb<T> value, Gamut policy) -> std::expected<LinearRgb<T>, NumericError>
	{
		if (!detail::finite(value.rgb))
			return std::unexpected(NumericError::non_finite);
		for (auto& x : std::span{value.rgb.coefficients().data(), 3})
		{
			if (policy == Gamut::reject && (x < T{} || x > T{1}))
				return std::unexpected(NumericError::out_of_range);
			x = std::clamp(x, T{}, T{1});
		}
		return LinearRgb<T>::make(value.rgb);
	}

	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto to_oklab(HdrRgb<T> value) -> std::expected<Oklab<T>, NumericError>
	{
		if (!detail::finite(value.rgb))
			return std::unexpected(NumericError::non_finite);
		auto a = color_detail::transform(value.rgb, {.4122214708, .5363325363, .0514459929, .2119034982, .6806995451,
		                                             .1073969566, .0883024619, .2817188376, .6299787005});
		for (auto& x : std::span{a.coefficients().data(), 3})
			x = std::cbrt(x);
		auto r = color_detail::transform(a, {.2104542553, .7936177850, -.0040720468, 1.9779984951, -2.4285922050,
		                                     .4505937099, .0259040371, .7827717662, -.8086757660});
		if (!detail::finite(r))
			return std::unexpected(NumericError::out_of_range);
		return Oklab<T>{r};
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto from_oklab(Oklab<T> value) -> std::expected<HdrRgb<T>, NumericError>
	{
		if (!detail::finite(value.lab))
			return std::unexpected(NumericError::non_finite);
		auto a = color_detail::transform(
			value.lab, {1, .3963377774, .2158037573, 1, -.1055613458, -.0638541728, 1, -.0894841775, -1.2914855480});
		for (auto& x : std::span{a.coefficients().data(), 3})
			x = x * x * x;
		auto r = color_detail::transform(a, {4.0767416621, -3.3077115913, .2309699292, -1.2684380046, 2.6097574011,
		                                     -.3413193965, -.0041960863, -.7034186147, 1.7076147010});
		if (!detail::finite(r))
			return std::unexpected(NumericError::out_of_range);
		return HdrRgb<T>{r};
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto expose(HdrRgb<T> value, std::type_identity_t<T> ev) -> std::expected<HdrRgb<T>, NumericError>
	{
		if (!detail::finite(value.rgb) || !std::isfinite(ev))
			return std::unexpected(NumericError::non_finite);
		if (std::ranges::min(std::span{value.rgb.coefficients().data(), 3}) < T{})
			return std::unexpected(NumericError::invalid_argument);
		auto rgb = scale(value.rgb, std::exp2(ev));
		if (!detail::finite(rgb))
			return std::unexpected(NumericError::out_of_range);
		return HdrRgb<T>{rgb};
	}
	template <detail::SupportedCoefficient T>
	[[nodiscard]] auto tone_map(HdrRgb<T> value, std::type_identity_t<T> ev, Tone method)
		-> std::expected<LinearRgb<T>, NumericError>
	{
		auto light = expose(value, ev);
		if (!light)
			return std::unexpected(light.error());
		auto v = light->rgb;
		if (method == Tone::reinhard)
		{
			for (auto& x : std::span{v.coefficients().data(), 3})
				x /= T{1} + x;
		}
		else
		{
			v = color_detail::transform(v, {.59719, .35458, .04823, .076, .90834, .01566, .0284, .13383, .83777});
			for (auto& x : std::span{v.coefficients().data(), 3})
				x = (x * (x + static_cast<T>(.0245786)) - static_cast<T>(.000090537)) /
				    (x * (static_cast<T>(.983729) * x + static_cast<T>(.432951)) + static_cast<T>(.238081));
			v = color_detail::transform(
				v, {1.60475, -.53108, -.07367, -.10208, 1.10813, -.00605, -.00327, -.07276, 1.07602});
		}
		if (!detail::finite(v))
			return std::unexpected(NumericError::out_of_range);
		return bounded_color(HdrRgb<T>{v}, Gamut::clamp);
	}
} // namespace almond::math::graphics
