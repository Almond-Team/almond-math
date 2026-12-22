#pragma once
#include "almond/math/geometry/affine.hpp"
#include "almond/math/storage/operation_buffers.hpp"

namespace almond::math::batch::gs
{
	enum class Path
	{
		scalar,
		automatic,
		simd
	};
	using Error = storage::BufferError;
	namespace buffers
	{
		template <class T>
		auto region(std::span<T> data) -> storage::detail::Region
		{
			return {storage::detail::address(data.data()), 0, data.size_bytes(), size_t(!data.empty())};
		}
	} // namespace buffers
	/// Exact in-place is supported per axis. All inputs at index i are read before any result at i is written.
	auto transform_centers(const geometry::Affine<float, void>& map, std::array<std::span<const float>, 3> input,
	                       std::array<std::span<float>, 3> output, Path path = Path::automatic)
		-> std::expected<Path, Error>;
} // namespace almond::math::batch::gs
