#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vulkan/vulkan.h>

#include "gpu.hpp"

namespace gs_gpu
{
	namespace
	{
		using Clock = std::chrono::steady_clock;
		namespace fs = std::filesystem;
		using U = std::uint32_t;
		constexpr auto storage = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;

		auto micros(Clock::time_point start) -> double
		{
			return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
		}
		void check(VkResult rc)
		{
			if (rc != VK_SUCCESS)
				throw std::runtime_error("GS Vulkan failure " + std::to_string(rc));
		}
		void ensure(bool ok, const char* message)
		{
			if (!ok)
				throw std::runtime_error(message);
		}
		auto program() -> std::vector<U>
		{
			fs::path directory;
#ifdef _MSC_VER
			char* raw{};
			std::size_t length{};
			ensure(_dupenv_s(&raw, &length, "ALMOND_GS_SHADERS") == 0, "Invalid GS shader directory");
			const std::unique_ptr<char, decltype(&std::free)> owner(raw, &std::free);
			const auto* env = owner.get();
#else
			const auto* env = std::getenv("ALMOND_GS_SHADERS");
#endif
			if (env && *env)
				directory = env;
			else
			{
				fs::path base = "build/gpu";
				std::ifstream file(base / "current.json");
				const std::string json{std::istreambuf_iterator<char>(file), {}};
				auto pos = json.find("\"run\"");
				ensure(pos != std::string::npos, "Run tools/gpu/build.ps1 or set ALMOND_GS_SHADERS");
				pos = json.find('"', pos + 5);
				ensure(pos != std::string::npos, "Invalid build/gpu/current.json");
				auto run = json.substr(pos + 1, 32);
				ensure(run.size() == 32 && run.find_first_not_of("0123456789abcdef") == std::string::npos,
				       "Invalid GPU run ID");
				directory = base / "runs" / run;
			}
			if (!fs::exists(directory / "splat_viewer.spv"))
				directory /= "precise-column/ir";
			std::ifstream in(directory / "splat_viewer.spv", std::ios::binary | std::ios::ate);
			auto bytes = static_cast<std::streamoff>(in.tellg());
			ensure(bytes > 0 && bytes % 4 == 0, "Missing or invalid splat_viewer.spv");
			std::vector<U> words(static_cast<std::size_t>(bytes / 4));
			ensure(bool(in.seekg(0).read(reinterpret_cast<char*>(words.data()), bytes)) && words[0] == 0x07230203,
			       "Invalid SPIR-V");
			return words;
		}

		struct alignas(16) Packed
		{
			Splat splat;
			U padding{};
		};
		struct Params
		{
			U width, height, count, capacity;
			U stage, sequence, stride, rowGroups;
			U tileColumns, wordsPerTile, chunkSize;
			float threshold;
		};
		static_assert(sizeof(Packed) == 48 && offsetof(Splat, id) == 40 && sizeof(Params) == 48);

		struct Buffer
		{
			VkBuffer handle{};
			VkDeviceMemory memory{};
			VkDeviceSize capacity{};
			void* mapped{};
			bool coherent{};
			void release(VkDevice device)
			{
				if (mapped)
					vkUnmapMemory(device, memory);
				if (handle)
					vkDestroyBuffer(device, handle, nullptr);
				if (memory)
					vkFreeMemory(device, memory, nullptr);
				*this = {};
			}
			void reserve(VkDevice device, const VkPhysicalDeviceMemoryProperties& types, VkDeviceSize bytes)
			{
				if (capacity >= bytes)
					return;
				release(device);
				VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
				info.size = bytes;
				info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
				check(vkCreateBuffer(device, &info, nullptr, &handle));
				VkMemoryRequirements req{};
				vkGetBufferMemoryRequirements(device, handle, &req);
				U index = types.memoryTypeCount;
				for (U j = 0; j < types.memoryTypeCount; ++j)
				{
					auto flags = types.memoryTypes[j].propertyFlags;
					if (!(req.memoryTypeBits & (1u << j)) || !(flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
						continue;
					index = j;
					coherent = (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
					if (coherent && (flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT))
						break;
				}
				ensure(index < types.memoryTypeCount, "No host-visible GS storage");
				VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, index};
				check(vkAllocateMemory(device, &ai, nullptr, &memory));
				check(vkBindBufferMemory(device, handle, memory, 0));
				check(vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &mapped));
				capacity = bytes;
			}
			void sync(VkDevice device, bool upload) const
			{
				if (coherent)
					return;
				VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, memory, 0, VK_WHOLE_SIZE};
				check(upload ? vkFlushMappedMemoryRanges(device, 1, &r) :
				               vkInvalidateMappedMemoryRanges(device, 1, &r));
			}
		};

		// One client context per calling thread. Reuse resources after the previous
		// fence, including the descriptor set, the compiled pipeline and buffers.
		struct Renderer
		{
			VkInstance instance{};
			VkDevice dev{};
			VkQueue queue{};
			VkPhysicalDeviceProperties props{};
			VkPhysicalDeviceMemoryProperties memory{};
			VkCommandPool commands{};
			VkCommandBuffer cmd{};
			VkDescriptorSetLayout descriptors{};
			VkDescriptorPool pool{};
			VkDescriptorSet set{};
			VkPipelineLayout layout{};
			VkShaderModule shader{};
			VkPipeline pipeline{};
			VkQueryPool queries{};
			VkFence fence{};
			U timestampBits{};
			std::array<Buffer, 4> buffers{};

			Renderer() = default;
			Renderer(const Renderer&) = delete;
			auto operator=(const Renderer&) -> Renderer& = delete;

			~Renderer()
			{
				if (dev)
				{
					vkDeviceWaitIdle(dev);
					for (auto& b : buffers)
						b.release(dev);
					vkDestroyFence(dev, fence, nullptr);
					vkDestroyQueryPool(dev, queries, nullptr);
					vkDestroyPipeline(dev, pipeline, nullptr);
					vkDestroyShaderModule(dev, shader, nullptr);
					vkDestroyPipelineLayout(dev, layout, nullptr);
					vkDestroyDescriptorPool(dev, pool, nullptr);
					vkDestroyDescriptorSetLayout(dev, descriptors, nullptr);
					vkDestroyCommandPool(dev, commands, nullptr);
					vkDestroyDevice(dev, nullptr);
				}
				if (instance)
					vkDestroyInstance(instance, nullptr);
			}

			void initialize()
			{
				auto code = program();
				VkApplicationInfo app{
					VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "almond GS", 1, nullptr, 0, VK_API_VERSION_1_2};
				VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, nullptr, 0, &app};
				check(vkCreateInstance(&ci, nullptr, &instance));
				U total{};
				check(vkEnumeratePhysicalDevices(instance, &total, nullptr));
				std::vector<VkPhysicalDevice> devices(total);
				check(vkEnumeratePhysicalDevices(instance, &total, devices.data()));
				VkPhysicalDevice selected{};
				U family{};
				for (auto candidate : devices)
				{
					VkPhysicalDeviceProperties p{};
					vkGetPhysicalDeviceProperties(candidate, &p);
					if (p.apiVersion < VK_API_VERSION_1_2 || (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU &&
					                                          p.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU))
						continue;
					U n{};
					vkGetPhysicalDeviceQueueFamilyProperties(candidate, &n, nullptr);
					std::vector<VkQueueFamilyProperties> families(n);
					vkGetPhysicalDeviceQueueFamilyProperties(candidate, &n, families.data());
					for (U j = 0; j < n; ++j)
					{
						if (!(families[j].queueFlags & VK_QUEUE_COMPUTE_BIT))
							continue;
						selected = candidate;
						props = p;
						family = j;
						timestampBits = families[j].timestampValidBits;
						break;
					}
					if (selected && props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)
						break;
				}
				ensure(selected != VK_NULL_HANDLE, "No physical Vulkan 1.2 compute device");
				vkGetPhysicalDeviceMemoryProperties(selected, &memory);
				const float priority = 1.f;
				VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, family, 1, &priority};
				VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
				deviceInfo.queueCreateInfoCount = 1;
				deviceInfo.pQueueCreateInfos = &q;
				check(vkCreateDevice(selected, &deviceInfo, nullptr, &dev));
				vkGetDeviceQueue(dev, family, 0, &queue);
				VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, family};
				check(vkCreateCommandPool(dev, &pc, nullptr, &commands));
				VkCommandBufferAllocateInfo ac{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, commands,
				                               VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
				check(vkAllocateCommandBuffers(dev, &ac, &cmd));
				VkDescriptorSetLayoutBinding bindings[4]{};
				for (U i = 0; i < 4; ++i)
					bindings[i] = {i, storage, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
				VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4,
				                                   bindings};
				check(vkCreateDescriptorSetLayout(dev, &dl, nullptr, &descriptors));
				VkDescriptorPoolSize size{storage, 4};
				VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 1, 1, &size};
				check(vkCreateDescriptorPool(dev, &pi, nullptr, &pool));
				VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool, 1,
				                                  &descriptors};
				check(vkAllocateDescriptorSets(dev, &alloc, &set));
				VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Params)};
				VkPipelineLayoutCreateInfo lc{
					VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &descriptors, 1, &range};
				check(vkCreatePipelineLayout(dev, &lc, nullptr, &layout));
				VkShaderModuleCreateInfo sc{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size() * 4,
				                            code.data()};
				check(vkCreateShaderModule(dev, &sc, nullptr, &shader));
				VkComputePipelineCreateInfo pipelineInfo{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
				pipelineInfo.layout = layout;
				pipelineInfo.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
				                      nullptr,
				                      0,
				                      VK_SHADER_STAGE_COMPUTE_BIT,
				                      shader,
				                      "main",
				                      nullptr};
				check(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline));
				VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
				check(vkCreateFence(dev, &fc, nullptr, &fence));
				if (timestampBits)
				{
					VkQueryPoolCreateInfo qc{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0,
					                         VK_QUERY_TYPE_TIMESTAMP, 4};
					check(vkCreateQueryPool(dev, &qc, nullptr, &queries));
				}
			}

			static auto validate(const Splat& s) -> bool
			{
				const float det = s.qxx * s.qyy - s.qxy * s.qxy;
				return std::isfinite(s.x) && std::isfinite(s.y) && std::isfinite(s.depth) && s.alpha >= 0 &&
				       s.alpha <= 1 && std::isfinite(det) && det > 0 && s.qxx > 0 && std::isfinite(s.r) &&
				       std::isfinite(s.g) && std::isfinite(s.b);
			}
			void dispatch(Params& p, U stage, U work)
			{
				const auto groups = (work + 63) / 64;
				p.stage = stage;
				p.rowGroups = std::min(groups, props.limits.maxComputeWorkGroupCount[0]);
				const auto rows = (groups + p.rowGroups - 1) / p.rowGroups;
				ensure(rows <= props.limits.maxComputeWorkGroupCount[1], "Too many GS workgroups");
				vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(p), &p);
				vkCmdDispatch(cmd, p.rowGroups, rows, 1);
				VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
				                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
				vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
				                     1, &barrier, 0, nullptr, 0, nullptr);
			}
			auto draw(std::span<const Splat> splats, U width, U height, float threshold, Clock::time_point start)
				-> Frame
			{
				const auto limit = props.limits.maxStorageBufferRange;
				ensure(width && height && std::uint64_t(width) * height <= limit / 16 &&
				           splats.size() <= limit / sizeof(Packed),
				       "GS framebuffer or input exceeds device range");
				ensure(threshold > 0 && threshold <= 1, "Invalid GS threshold");
				Frame result{};
				result.device = props.deviceName;
				const U n = static_cast<U>(splats.size()), pixels = width * height;
				Params p{width, height, n, std::bit_ceil(n), 0, 0, 0, 0, (width + 15) / 16, 1, 1, threshold};
				const auto tiles = std::uint64_t(p.tileColumns) * ((height + 15) / 16);
				const auto scratch = std::min(limit, 64u << 20);
				while (true)
				{
					p.wordsPerTile = std::max(1u, ((n + p.chunkSize - 1) / p.chunkSize + 31) / 32);
					if ((1 + tiles * p.wordsPerTile) * 4 <= scratch)
						break;
					ensure(p.wordsPerTile > 1, "GS binning exceeds scratch limit");
					p.chunkSize *= 2;
				}
				const VkDeviceSize lengths[] = {std::max(1u, n) * sizeof(Packed), 4ull * p.capacity,
				                                (1 + tiles * p.wordsPerTile) * 4, 16ull * pixels};
				for (U i = 0; i < 4; ++i)
				{
					auto& b = buffers[i];
					b.reserve(dev, memory, lengths[i]);
					VkDescriptorBufferInfo info{b.handle, 0, lengths[i]};
					VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
					                           nullptr,
					                           set,
					                           i,
					                           0,
					                           1,
					                           storage,
					                           nullptr,
					                           &info,
					                           nullptr};
					vkUpdateDescriptorSets(dev, 1, &write, 0, nullptr);
				}
				auto packed = static_cast<Packed*>(buffers[0].mapped);
				result.setup_us = micros(start);
				auto upload = Clock::now();
				for (U i = 0; i < n; ++i)
				{
					ensure(validate(splats[i]), "Invalid GS attributes or conic");
					packed[i] = {splats[i], 0};
				}
				buffers[0].sync(dev, true);
				result.upload_us = micros(upload);
				auto submit = Clock::now();
				check(vkResetCommandPool(dev, commands, 0));
				check(vkResetFences(dev, 1, &fence));
				VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
				check(vkBeginCommandBuffer(cmd, &begin));
				vkCmdFillBuffer(cmd, buffers[2].handle, 0, lengths[2], 0);
				VkMemoryBarrier initial{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
				                        VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
				                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
				vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
				                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &initial, 0, nullptr, 0, nullptr);
				vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
				vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
				if (queries)
					vkCmdResetQueryPool(cmd, queries, 0, 4);
				auto stamp = [&](U i)
				{
					if (queries)
						vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, i);
				};
				stamp(0);
				dispatch(p, 0, p.capacity);
				for (p.sequence = 2; p.sequence <= p.capacity; p.sequence *= 2)
					for (p.stride = p.sequence / 2; p.stride; p.stride /= 2)
						dispatch(p, 1, p.capacity / 2);
				stamp(1);
				if (n)
					dispatch(p, 2, n);
				stamp(2);
				dispatch(p, 3, pixels);
				stamp(3);
				VkMemoryBarrier download{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
				                         VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
				                         VK_ACCESS_HOST_READ_BIT};
				vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
				                     VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &download, 0, nullptr, 0, nullptr);
				check(vkEndCommandBuffer(cmd));
				VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
				info.commandBufferCount = 1;
				info.pCommandBuffers = &cmd;
				check(vkQueueSubmit(queue, 1, &info, fence));
				result.submit_us = micros(submit);
				auto wait = Clock::now();
				check(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
				result.wait_us = micros(wait);
				auto read = Clock::now();
				buffers[2].sync(dev, false);
				buffers[3].sync(dev, false);
				result.visible = *static_cast<const U*>(buffers[2].mapped);
				result.rgba.resize(pixels);
				std::memcpy(result.rgba.data(), buffers[3].mapped, lengths[3]);
				result.read_us = micros(read);
				if (queries)
				{
					std::uint64_t ticks[4]{};
					check(vkGetQueryPoolResults(dev, queries, 0, 4, sizeof(ticks), ticks, sizeof(ticks[0]),
					                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
					auto delta = [&](U i)
					{
						auto mask = std::numeric_limits<std::uint64_t>::max() >> (64 - timestampBits);
						return double((ticks[i + 1] - ticks[i]) & mask) * props.limits.timestampPeriod / 1000.;
					};
					result.sort_us = delta(0);
					result.bin_us = delta(1);
					result.raster_us = delta(2);
					result.gpu_us = result.sort_us + result.bin_us + result.raster_us;
				}
				result.frame_us = micros(start);
				return result;
			}
		};
	} // namespace

	auto render(std::span<const Splat> splats, unsigned width, unsigned height, float threshold) -> Frame
	{
		const auto start = Clock::now();
		thread_local std::unique_ptr<Renderer> renderer;
		if (!renderer)
		{
			auto next = std::make_unique<Renderer>();
			next->initialize();
			renderer = std::move(next);
		}
		return renderer->draw(splats, width, height, threshold, start);
	}
} // namespace gs_gpu
