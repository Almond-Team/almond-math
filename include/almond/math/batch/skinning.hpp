#pragma once
#include "almond/math/batch/prepared.hpp"
#include "almond/math/geometry/skinning.hpp"
namespace almond::math::batch
{
	template <typename T>
	struct Influences
	{
		std::array<std::uint32_t, 4> indices;
		std::array<T, 4> weights;
	};
	namespace detail
	{
		template <typename T>
		struct Palette
		{
			MemoryRegion memory;
			const void* context;
			const numbers::DualQuat<T>& (*read)(const void*, std::size_t) noexcept;
		};
		template <typename T>
		auto skin(const Palette<T>& palette, StridedSpan<const Influences<T>> influences, const ReadBuffer<T>& input,
		          const WriteBuffer<T>& output, std::span<LaneStatus> statuses, bool same_frame,
		          bool translate) noexcept -> std::expected<void, BatchError>;
	} // namespace detail
	template <typename T, typename A, typename B, geometry::SpatialRole Role, std::size_t K>
	requires(Role == geometry::SpatialRole::point || Role == geometry::SpatialRole::normal ||
	         Role == geometry::SpatialRole::direction)
	[[nodiscard]] auto dqs4(std::span<const geometry::SkinBone<T, A, B>, K> palette,
	                        StridedSpan<const Influences<T>> influences,
	                        const geometry::SpatialSetView<const T, A, Role>& input,
	                        const geometry::SpatialSetView<T, B, Role>& output, std::span<LaneStatus> statuses) noexcept
	{
		using Bone = geometry::SkinBone<T, A, B>;
		detail::Palette<T> bones{detail::address_region(*StridedSpan<const Bone>::make(palette, palette.size())),
		                         &palette, [](const void* ctx, std::size_t index) noexcept -> const auto&
		                         {
									 return (*static_cast<const std::span<const Bone, K>*>(ctx))[index].pair();
								 }};
		return detail::skin(bones, influences, detail::prepare_input(input), detail::prepare_output(output), statuses,
		                    std::same_as<A, B>, Role == geometry::SpatialRole::point);
	}
} // namespace almond::math::batch
