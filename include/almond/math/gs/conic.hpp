#pragma once

#include <algorithm>
#include <cmath>
#include <expected>
#include <limits>

#include "almond/math/core/numeric_error.hpp"

namespace almond::math::gs
{
	template <typename T>
	struct ScreenCovariance
	{
		T xx{}, xy{}, yy{};
	};

	template <typename T>
	struct Conic
	{
		T xx{}, xy{}, yy{};
	};

	namespace conic_detail
	{
		template <typename T>
		[[nodiscard]] auto scaled_determinant(ScreenCovariance<T> c) -> std::expected<T, NumericError>
		{
			if (!std::isfinite(c.xx) || !std::isfinite(c.xy) || !std::isfinite(c.yy))
				return std::unexpected(NumericError::non_finite);
			if (c.xx < 0 || c.yy < 0 || std::abs(c.xy) > std::max(c.xx, c.yy))
				return std::unexpected(NumericError::invalid_argument);
			const T m = std::max(c.xx, c.yy);
			if (m == 0)
				return T{};
			const T b = c.xy / m;
			const T d = std::fma(-b, b, std::min(c.xx, c.yy) / m);
			if (d < -T{4} * std::numeric_limits<T>::epsilon() * b * b)
				return std::unexpected(NumericError::invalid_argument);
			return std::max(d, T{});
		}
	} // namespace conic_detail

	template <typename T>
	[[nodiscard]] auto make_conic(ScreenCovariance<T> c) -> std::expected<Conic<T>, NumericError>
	{
		const auto det = conic_detail::scaled_determinant(c);
		if (!det)
			return std::unexpected(det.error());
		if (*det == 0)
			return std::unexpected(NumericError::singular);
		const T m = std::max(c.xx, c.yy);
		const T k = (T{1} / m) / *det;
		const Conic<T> q{c.yy / m * k, -c.xy / m * k, c.xx / m * k};
		if (!std::isfinite(k) || q.xx <= 0 || q.yy <= 0)
			return std::unexpected(NumericError::out_of_range);
		return q;
	}

	template <typename T>
	[[nodiscard]] auto squared_radius(Conic<T> q, T dx, T dy) -> T
	{
		return dx * (q.xx * dx + q.xy * dy) + dy * (q.xy * dx + q.yy * dy);
	}

	template <typename T>
	[[nodiscard]] auto weight(Conic<T> q, T dx, T dy, T peak = T{1}) -> T
	{
		return peak * std::exp(-squared_radius(q, dx, dy) / T{2});
	}

	template <typename T>
	struct Rectangle
	{
		T left{}, top{}, right{}, bottom{};
	};

	template <typename T>
	struct Ellipse
	{
		T x{}, y{}, radius_x{}, radius_y{}, radius_squared{};
		Conic<T> conic{};
		[[nodiscard]] auto empty() const -> bool
		{
			return radius_squared == T{};
		}
	};

	template <typename T>
	[[nodiscard]] auto support_ellipse(ScreenCovariance<T> c, T x, T y, T peak, T threshold)
		-> std::expected<Ellipse<T>, NumericError>
	{
		if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(peak) || !std::isfinite(threshold))
			return std::unexpected(NumericError::non_finite);
		if (peak < 0 || threshold <= 0)
			return std::unexpected(NumericError::invalid_argument);
		if (peak <= threshold)
			return Ellipse<T>{};
		auto q = make_conic(c);
		if (!q)
			return std::unexpected(q.error());
		const T ratio = (peak - threshold) / threshold;
		const T k2 = T{2} * (std::isfinite(ratio) ? std::log1p(ratio) : std::log(peak) - std::log(threshold));
		const T k = std::sqrt(k2);
		return Ellipse<T>{x, y, k * std::sqrt(c.xx), k * std::sqrt(c.yy), k2, *q};
	}

	/// Pixel indices in [left,right) x [top,bottom). Centres are i + 1/2 in viewport coordinates.
	struct PixelBounds
	{
		int left{}, top{}, right{}, bottom{};
		[[nodiscard]] auto empty() const -> bool
		{
			return left >= right || top >= bottom;
		}
	};

	template <typename T>
	[[nodiscard]] auto pixel_bounds(const Ellipse<T>& e, PixelBounds clip) -> PixelBounds
	{
		if (e.empty() || clip.empty())
			return {};
		const auto bound = [](T center, T r, int lo, int hi, bool upper)
		{
			// Round outward even when a threshold touches a pixel centre.
			const double v =
				static_cast<double>(center) + (upper ? static_cast<double>(r) : -static_cast<double>(r)) - 0.5;
			const double n =
				upper ? std::floor(std::nextafter(v, INFINITY)) + 1 : std::ceil(std::nextafter(v, -INFINITY));
			return static_cast<int>(std::clamp(n, static_cast<double>(lo), static_cast<double>(hi)));
		};
		return {
			bound(e.x, e.radius_x, clip.left, clip.right, false), bound(e.y, e.radius_y, clip.top, clip.bottom, false),
			bound(e.x, e.radius_x, clip.left, clip.right, true), bound(e.y, e.radius_y, clip.top, clip.bottom, true)};
	}

	/// The minimum of a positive definite quadratic lies at the centre or on an edge.
	template <typename T>
	[[nodiscard]] auto intersects(const Ellipse<T>& e, Rectangle<T> rect) -> bool
	{
		if (e.empty() || rect.right < rect.left || rect.bottom < rect.top)
			return false;
		const auto [x0, y0, x1, y1] =
			Rectangle<T>{rect.left - e.x, rect.top - e.y, rect.right - e.x, rect.bottom - e.y};
		if (x0 <= 0 && x1 >= 0 && y0 <= 0 && y1 >= 0)
			return true;
		const auto q = e.conic;
		for (T x : {x0, x1})
			if (squared_radius(q, x, std::clamp(-q.xy * x / q.yy, y0, y1)) < e.radius_squared)
				return true;
		for (T y : {y0, y1})
			if (squared_radius(q, std::clamp(-q.xy * y / q.xx, x0, x1), y) < e.radius_squared)
				return true;
		return false;
	}
} // namespace almond::math::gs
