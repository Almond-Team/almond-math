#pragma once

#include "almond/math/spectral/sh/filter.hpp"
#include "almond/math/spectral/sh/projection.hpp"
#include "almond/math/spectral/sh/rotation.hpp"

namespace almond::math::examples
{
	/// Rotate an RGB environment, convolve with the clamped cosine and evaluate the diffuse response.
	/// Rows of rgb are latitude-major pixels, columns are linear RGB. No exposure or display transform.
	inline auto diffuse_environment(MatrixView<const double> rgb, std::size_t width, const lie::SO<3, double>& rotation,
	                                geometry::Direction<double> normal)
		-> std::expected<std::array<double, 3>, NumericError>
	{
		if (!width || rgb.empty() || rgb.columns() != 3 || rgb.rows() % width)
			return std::unexpected(NumericError::invalid_argument);
		auto source = sh::Projection<>::make(3, 3).value();
		for (std::size_t i = 0; i < rgb.rows(); ++i)
		{
			const auto pixel = sh::latlong(width, rgb.rows() / width, i % width, i / width);
			if (!pixel)
				return std::unexpected(pixel.error());
			const auto ok = source.add(*pixel, std::array{rgb(i, 0), rgb(i, 1), rgb(i, 2)});
			if (!ok)
				return std::unexpected(ok.error());
		}
		auto target = sh::Projection<>::make(3, 3).value();
		const auto plan = sh::Rotation::make(3, rotation).value();
		auto moved = plan.apply(std::as_const(source).coefficients(), target.coefficients());
		if (!moved)
			return std::unexpected(moved.error());
		std::array<double, 4> gains;
		for (unsigned l = 0; l <= 3; ++l)
			gains[l] = sh::lambert_multiplier(l, sh::Lambert::unit_albedo);
		if (auto ok = sh::filter(target.coefficients(), gains); !ok)
			return std::unexpected(ok.error());
		return target.evaluate<3>(normal);
	}
} // namespace almond::math::examples
