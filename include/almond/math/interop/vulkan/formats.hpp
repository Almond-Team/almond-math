#pragma once
#include <expected>
#include <limits>
#include <span>
#include <vulkan/vulkan_core.h>

#include "almond/math/gpu/layout.hpp"

namespace almond::math::interop::vulkan
{
	enum class Error
	{
		feature,
		offset,
		dynamic,
		range,
		stride,
		capacity,
		overflow,
		binding,
		rate,
		location,
		format,
		support,
		limit
	};
	struct Features
	{
		bool scalar_block_layout{}, uniform_standard_layout{};
	};
	struct Buffer
	{
		gpu::Resource resource;
		VkDeviceSize offset, dynamic_offset, range, buffer_size;
		VkDeviceSize size, stride, count;
		Features required{};
	};
	using Check = std::expected<void, Error>;
	[[nodiscard]] constexpr auto check(const Buffer& b, const VkPhysicalDeviceLimits& limits, Features enabled = {})
		-> Check
	{
		if ((b.required.scalar_block_layout && !enabled.scalar_block_layout) ||
		    (b.required.uniform_standard_layout && !enabled.uniform_standard_layout))
			return std::unexpected(Error::feature);
		const bool uniform = b.resource == gpu::Resource::uniform;
		const auto alignment =
			uniform ? limits.minUniformBufferOffsetAlignment : limits.minStorageBufferOffsetAlignment;
		const auto maximum = uniform ? limits.maxUniformBufferRange : limits.maxStorageBufferRange;
		if (!alignment || b.offset % alignment)
			return std::unexpected(Error::offset);
		if (b.dynamic_offset % alignment || b.dynamic_offset > UINT32_MAX)
			return std::unexpected(Error::dynamic);
		if (!b.size || b.stride < b.size)
			return std::unexpected(Error::stride);
		constexpr auto max = std::numeric_limits<VkDeviceSize>::max();
		if (b.dynamic_offset > max - b.offset || (b.count && b.count - 1 > (max - b.size) / b.stride))
			return std::unexpected(Error::overflow);
		const auto start = b.offset + b.dynamic_offset;
		if (b.range > max - start)
			return std::unexpected(Error::overflow);
		if (!b.range || b.range > maximum || (b.count && b.range < b.size + (b.count - 1) * b.stride))
			return std::unexpected(Error::range);
		if (start + b.range > b.buffer_size)
			return std::unexpected(Error::capacity);
		return {};
	}

	enum class Encoding
	{
		fp32,
		unorm8,
		snorm8,
		uint8,
		unorm16,
		snorm16,
		half
	};
	struct Attribute
	{
		std::uint32_t location, offset, lanes;
		Encoding encoding;
	};
	[[nodiscard]] constexpr auto format(const Attribute& a) -> VkFormat
	{
		switch (a.encoding)
		{
			case Encoding::fp32:
				switch (a.lanes)
				{
					case 1:
						return VK_FORMAT_R32_SFLOAT;
					case 2:
						return VK_FORMAT_R32G32_SFLOAT;
					case 3:
						return VK_FORMAT_R32G32B32_SFLOAT;
					case 4:
						return VK_FORMAT_R32G32B32A32_SFLOAT;
					default:
						return VK_FORMAT_UNDEFINED;
				}
			case Encoding::unorm8:
				return a.lanes == 4 ? VK_FORMAT_R8G8B8A8_UNORM : VK_FORMAT_UNDEFINED;
			case Encoding::snorm8:
				return a.lanes == 4 ? VK_FORMAT_R8G8B8A8_SNORM : VK_FORMAT_UNDEFINED;
			case Encoding::uint8:
				return a.lanes == 4 ? VK_FORMAT_R8G8B8A8_UINT : VK_FORMAT_UNDEFINED;
			case Encoding::unorm16:
				return a.lanes == 2 ? VK_FORMAT_R16G16_UNORM : VK_FORMAT_UNDEFINED;
			case Encoding::snorm16:
				return a.lanes == 2 ? VK_FORMAT_R16G16_SNORM : VK_FORMAT_UNDEFINED;
			case Encoding::half:
				return a.lanes == 2 ? VK_FORMAT_R16G16_SFLOAT : VK_FORMAT_UNDEFINED;
		}
		return VK_FORMAT_UNDEFINED;
	}
	[[nodiscard]] constexpr auto affine_rows(std::uint32_t first) -> std::array<Attribute, 3>
	{
		return {
			{{first, 0, 4, Encoding::fp32}, {first + 1, 16, 4, Encoding::fp32}, {first + 2, 32, 4, Encoding::fp32}}};
	}
	[[nodiscard]] auto vertex_input(const VkPhysicalDeviceLimits& limits, VkVertexInputBindingDescription expected,
	                                std::span<const Attribute> fields, VkVertexInputBindingDescription binding,
	                                std::span<const VkVertexInputAttributeDescription> attrs, auto properties) -> Check
	{
		if (binding.binding != expected.binding)
			return std::unexpected(Error::binding);
		if (binding.inputRate != expected.inputRate)
			return std::unexpected(Error::rate);
		if (binding.stride != expected.stride)
			return std::unexpected(Error::stride);
		if (binding.binding >= limits.maxVertexInputBindings || binding.stride > limits.maxVertexInputBindingStride ||
		    attrs.size() > limits.maxVertexInputAttributes)
			return std::unexpected(Error::limit);
		for (const auto& field : fields)
		{
			if (field.location >= limits.maxVertexInputAttributes ||
			    field.offset > limits.maxVertexInputAttributeOffset)
				return std::unexpected(Error::limit);
			if (std::ranges::count(attrs, field.location, &VkVertexInputAttributeDescription::location) != 1)
				return std::unexpected(Error::location);
			const auto& a = *std::ranges::find(attrs, field.location, &VkVertexInputAttributeDescription::location);
			if (a.binding != binding.binding)
				return std::unexpected(Error::binding);
			if (a.offset != field.offset)
				return std::unexpected(Error::offset);
			if (a.format == VK_FORMAT_UNDEFINED || a.format != format(field))
				return std::unexpected(Error::format);
			const auto bytes = field.encoding == Encoding::fp32 ? 4 * field.lanes : 4;
			if (a.offset > binding.stride || bytes > binding.stride - a.offset)
				return std::unexpected(Error::stride);
			if (!(properties(a.format).bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT))
				return std::unexpected(Error::support);
		}
		return {};
	}
} // namespace almond::math::interop::vulkan
