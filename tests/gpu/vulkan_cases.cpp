#include "almond/math/interop/vulkan/formats.hpp"
#include "check.hpp"

namespace gpu_tests
{
	void vulkan_cases()
	{
		using namespace almond::math::interop::vulkan;
		VkPhysicalDeviceLimits limits{};
		limits.maxStorageBufferRange = 128;
		limits.minStorageBufferOffsetAlignment = 64;
		const Buffer good{almond::math::gpu::Resource::storage, 64, 0, 96, 160, 48, 48, 2};
		require(check(good, limits).has_value());
		auto b = good;
		b.offset = 48;
		require(check(b, limits).error() == Error::offset);
		b = good;
		b.dynamic_offset = 48;
		require(check(b, limits).error() == Error::dynamic);
		b = good;
		b.range = 95;
		require(check(b, limits).error() == Error::range);
		b = good;
		b.count = UINT64_MAX;
		require(check(b, limits).error() == Error::overflow);
		b = good;
		b.required = {true, true};
		require(check(b, limits, {true, false}).error() == Error::feature && check(b, limits, {true, true}));
		limits.minStorageBufferOffsetAlignment = 128;
		require(check(good, limits).error() == Error::offset);
		limits.maxVertexInputBindingStride = 64;
		limits.maxVertexInputAttributes = 8;
		limits.maxVertexInputBindings = 2;
		limits.maxVertexInputAttributeOffset = 48;
		auto props = [](VkFormat)
		{
			return VkFormatProperties{0, 0, VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT};
		};
		const VkVertexInputBindingDescription binding{1, 48, VK_VERTEX_INPUT_RATE_INSTANCE};
		const auto fields = affine_rows(2);
		std::array<VkVertexInputAttributeDescription, 3> rows{};
		for (unsigned i = 0; i < 3; ++i)
			rows[i] = {2 + i, 1, VK_FORMAT_R32G32B32A32_SFLOAT, i * 16};
		auto test = [&](auto current)
		{
			return vertex_input(limits, binding, fields, current, rows, props);
		};
		require(test(binding).has_value());
		require(!vertex_input(limits, binding, fields, binding, std::span{rows}.first(2), props));
		auto wrong = binding;
		wrong.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
		require(test(wrong).error() == Error::rate);
		wrong = binding;
		wrong.stride = 64;
		require(test(wrong).error() == Error::stride);
		rows[1].format = VK_FORMAT_R32G32B32A32_UINT;
		require(test(binding).error() == Error::format);
		std::array<Attribute, 1> color{{{2, 0, 4, Encoding::unorm8}}};
		rows[0].format = VK_FORMAT_R8G8B8A8_UINT;
		require(!vertex_input(limits, binding, color, binding, rows, props));
		rows[0].format = VK_FORMAT_R8G8B8A8_UNORM;
		require(vertex_input(limits, binding, color, binding, rows, props).has_value());
		require(!vertex_input(limits, binding, color, binding, rows,
		                      [](auto)
		                      {
								  return VkFormatProperties{};
							  }));
	}
} // namespace gpu_tests
