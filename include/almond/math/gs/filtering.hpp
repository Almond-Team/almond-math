#pragma once

#include "almond/math/gs/conic.hpp"
#include "almond/math/gs/geometry.hpp"

namespace almond::math::gs
{
	enum class ScreenFilter
	{
		original,
		minimum_variance,
		dilate,
		compensated
	};

	template <typename T>
	struct FilteredScreen
	{
		ScreenCovariance<T> covariance;
		T peak_scale{1};
		bool regularized{};
	};

	/// eps is a variance in square pixels. A singular footprint has no finite peak compensation.
	template <typename T>
	[[nodiscard]] auto filter_screen(ScreenCovariance<T> c, ScreenFilter mode, T eps = T{})
		-> std::expected<FilteredScreen<T>, NumericError>
	{
		if (!std::isfinite(eps) || eps < 0)
			return std::unexpected(NumericError::invalid_argument);
		auto before = conic_detail::scaled_determinant(c);
		if (!before)
			return std::unexpected(before.error());
		auto f = c;
		switch (mode)
		{
			case ScreenFilter::original:
				break;
			case ScreenFilter::minimum_variance:
				{
					// Clamp the eigenvalues independently to preserve the long axis.
					const T diff = (c.xx - c.yy) / 2;
					const T r = std::hypot(diff, c.xy);
					const T high = c.xx / 2 + c.yy / 2 + r;
					if (!std::isfinite(high))
						return std::unexpected(NumericError::out_of_range);
					if (high <= eps)
						f = {eps, 0, eps};
					else if (r > 0)
					{
						const T m = std::max(c.xx, c.yy);
						const T low = *before * (m / high) * m;
						const T shift = std::max(T{}, eps - low) / 2;
						f.xx += shift * (1 - diff / r);
						f.yy += shift * (1 + diff / r);
						f.xy -= shift * (c.xy / r);
					}
					break;
				}
			case ScreenFilter::dilate:
			case ScreenFilter::compensated:
				f.xx += eps;
				f.yy += eps;
				break;
			default:
				return std::unexpected(NumericError::invalid_argument);
		}
		auto after = conic_detail::scaled_determinant(f);
		if (!after)
			return std::unexpected(after.error());
		if (*after == 0)
			return std::unexpected(NumericError::singular);
		T scale = T{1};
		if (mode == ScreenFilter::compensated)
		{
			if (*before == 0)
				return std::unexpected(NumericError::singular);
			scale = std::max(c.xx, c.yy) / std::max(f.xx, f.yy) * std::sqrt(*before) / std::sqrt(*after);
		}
		return FilteredScreen<T>{f, scale, *before == 0};
	}

	/// A client policy supplies both its output covariance and its peak multiplier.
	template <typename T, typename Filter>
	[[nodiscard]] auto filter_custom(ScreenCovariance<T> c, Filter&& filter)
		-> std::expected<FilteredScreen<T>, NumericError>
	{
		const auto det = conic_detail::scaled_determinant(c);
		if (!det)
			return std::unexpected(det.error());
		FilteredScreen<T> result = filter(c);
		const auto valid = make_conic(result.covariance);
		if (!valid)
			return std::unexpected(valid.error());
		if (!std::isfinite(result.peak_scale) || result.peak_scale < 0)
			return std::unexpected(NumericError::invalid_argument);
		result.regularized = *det == 0;
		return result;
	}

	template <typename T, typename Frame>
	struct FilteredSpatial
	{
		Geometry<T, Frame> geometry;
		T peak_scale{1};
	};

	/// Add variance in scene units before projection. The new factor uses principal axes.
	template <typename T, typename Frame>
	[[nodiscard]] auto filter_spatial(const Geometry<T, Frame>& source, T variance, bool preserve_integral)
		-> std::expected<FilteredSpatial<T, Frame>, NumericError>
	{
		if (!std::isfinite(variance) || variance < 0)
			return std::unexpected(NumericError::invalid_argument);
		auto axes = linalg::principal_axes(source.factor);
		if (!axes)
			return std::unexpected(axes.error());
		FilteredSpatial<T, Frame> result{source};
		if (variance == 0)
			return result;
		for (std::size_t j = 0; j < 3; ++j)
		{
			const T old = axes->lengths[j];
			const T length = std::hypot(old, std::sqrt(variance));
			if (preserve_integral)
			{
				if (old == 0)
					return std::unexpected(NumericError::singular);
				result.peak_scale *= old / length;
			}
			for (std::size_t i = 0; i < 3; ++i)
				result.geometry.factor(i, j) = axes->orientation(i, j) * length;
		}
		return result;
	}
} // namespace almond::math::gs
