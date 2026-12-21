#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>

#include "almond/math/gpu/covariance.hpp"

namespace almond::math::gpu
{
	/// Packed word layouts for scalar buffers. Version and stride travel with the binding.
	enum class SpectralRecord
	{
		sh3,
		psh3,
		wave_frame,
		stokes,
		covariance3,
		covariance2,
		philox,
		category,
		surface,
		binary_chain,
		field
	};
	struct SpectralLayout
	{
		SpectralRecord record;
		std::uint32_t modes = 0, observations = 0;
		[[nodiscard]] constexpr auto words() const noexcept -> std::uint32_t
		{
			if (record != SpectralRecord::field && (modes != 0 || observations != 0))
				return 0;
			switch (record)
			{
				case SpectralRecord::sh3:
					return 16;
				case SpectralRecord::psh3:
					return 56;
				case SpectralRecord::wave_frame:
					return 9;
				case SpectralRecord::stokes:
					return 13;
				case SpectralRecord::covariance3:
					return CovarianceLayout::spatial.size();
				case SpectralRecord::covariance2:
					return CovarianceLayout::pixel.size();
				case SpectralRecord::philox:
					return 6;
				case SpectralRecord::category:
					return 4;
				case SpectralRecord::surface:
					return 12;
				case SpectralRecord::binary_chain:
					return 3;
				case SpectralRecord::field:
					{
						auto width = 7ull + 2ull * modes + 3ull * observations;
						return width > std::numeric_limits<std::uint32_t>::max() ? 0 :
						                                                           static_cast<std::uint32_t>(width);
					}
			}
			return 0;
		}
		/// Available bytes start at the binding offset. Shader indexing uses uint32 words.
		[[nodiscard]] constexpr auto accepts(std::uint32_t version, std::size_t stride_bytes, std::size_t count,
		                                     std::size_t available_bytes) const noexcept -> bool
		{
			auto width = words();
			return version == 1 && width != 0 && stride_bytes % 4 == 0 && stride_bytes / 4 == width &&
			       count <= available_bytes / stride_bytes &&
			       count <= std::numeric_limits<std::uint32_t>::max() / width;
		}
	};
} // namespace almond::math::gpu
