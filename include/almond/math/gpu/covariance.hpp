#pragma once

#include <array>
#include <cstddef>
#include <string_view>

namespace almond::math::gpu
{
	/// Packed scalar fields, independent of CPU tensor or SIMD alignment.
	struct CovarianceLayout
	{
		unsigned version = 1;
		std::size_t spatial_stride = 24;
		std::size_t pixel_stride = 12;
		static constexpr std::array<std::string_view, 6> spatial = {"xx", "xy", "xz", "yy", "yz", "zz"};
		static constexpr std::array<std::string_view, 3> pixel = {"xx", "xy", "yy"};
		[[nodiscard]] constexpr auto compatible() const noexcept -> bool
		{
			return version == 1 && spatial_stride == spatial.size() * sizeof(float) &&
			       pixel_stride == pixel.size() * sizeof(float);
		}
	};
} // namespace almond::math::gpu
