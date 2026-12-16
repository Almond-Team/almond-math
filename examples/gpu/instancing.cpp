#include "almond/math/interop/vulkan/formats.hpp"
auto main() -> int
{
	using namespace almond::math::interop::vulkan;
	VkPhysicalDeviceLimits limits{};
	limits.maxVertexInputBindings = 8;
	limits.maxVertexInputAttributes = 8;
	limits.maxVertexInputAttributeOffset = 256;
	limits.maxVertexInputBindingStride = 256;
	const VkVertexInputBindingDescription binding{0, 48, VK_VERTEX_INPUT_RATE_INSTANCE};
	const auto rows = affine_rows(2);
	std::array<VkVertexInputAttributeDescription, 3> attrs{};
	for (unsigned i = 0; i < 3; ++i)
		attrs[i] = {i + 2, 0, VK_FORMAT_R32G32B32A32_SFLOAT, i * 16};
	// Supply the application's cached device properties here.
	auto support = [](VkFormat)
	{
		return VkFormatProperties{0, 0, VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT};
	};
	return vertex_input(limits, binding, rows, binding, attrs, support) ? 0 : 1;
}
