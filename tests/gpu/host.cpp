#include <atomic>
#include <chrono>
#include <cstring>
#include <format>
#include <functional>
#include <map>

#include "almond/math/interop/spirv/inspect.hpp"
#include "almond/math/interop/vulkan/formats.hpp"
#include "fft_host.hpp"
#include "host.hpp"

namespace gpu_tests
{
	namespace
	{
		using namespace almond::math;
		using namespace gpu;
		using device::Cleanup;
		using device::Clock;
		using device::micros;
		using device::vk;
		VKAPI_ATTR VkBool32 VKAPI_CALL diagnostic(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
		                                          VkDebugUtilsMessageTypeFlagsEXT,
		                                          const VkDebugUtilsMessengerCallbackDataEXT* data, void* context)
		{
			const bool loader = data->pMessageIdName && std::string_view(data->pMessageIdName) == "Loader Message";
			std::cerr << (loader ? "loader " : "validation ") << data->pMessage << '\n';
			if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
				++*static_cast<std::atomic_uint*>(context);
			return VK_FALSE;
		}

		using device::Buffer;

		auto verify(const Pipeline& p, const Words& code, unsigned slot, std::size_t bytes) -> std::size_t
		{
			using namespace interop::spirv;
			auto actual =
				inspect(code, {Stage::compute, "main", 0, p.binding + slot, Resource::storage, Convention::slang});
			require(actual.has_value(), actual ? "" : actual.error().detail);
			require(actual->buffer_count == 2 && actual->local_size == std::array{p.group, 1u, 1u},
			        "ABI buffers/group");
			const auto& push = actual->push_constants;
			require(push && push->size == 4 && push->members.size() == 1 && push->members[0].scalar == Scalar::uint &&
			            push->members[0].offset == 0 && push->members[0].bits == 32,
			        "ABI count push constant");
			auto element = array(slot ? p.output : p.input, Layout::std430);
			auto block = record(Layout::std430, {element});
			for (auto& d : compare({Resource::storage, Layout::std430, block}, *actual))
				require(false, "ABI " + d.path + " " + d.property + " " + d.expected + " != " + d.actual);
			auto stride = *element.array_stride;
			require(stride && bytes % stride == 0 &&
			            required_bytes(actual->logical.record, bytes / stride, bytes) == bytes,
			        "ABI range");
			return stride;
		}
	} // namespace

	struct Host::Impl
	{
		std::atomic_uint errors{};
		Cleanup cleanup;
		VkInstance instance{};
		VkPhysicalDevice physical{};
		VkPhysicalDeviceMemoryProperties memory{};
		VkPhysicalDeviceLimits limits{};
		unsigned family{}, bits{};
		VkDevice device{};
		VkQueue queue{};
		VkCommandPool pool{};
		VkQueryPool queries{};

		void init(const std::string& uuid, bool validation, bool timestamps)
		{
			VkApplicationInfo app{
				VK_STRUCTURE_TYPE_APPLICATION_INFO, nullptr, "almond-math tests", 1, nullptr, 0, VK_API_VERSION_1_2};
			const char* layer = "VK_LAYER_KHRONOS_validation";
			const char* extension = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
			VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
			VkDebugUtilsMessengerCreateInfoEXT config{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
			ci.pApplicationInfo = &app;
			if (validation)
			{
				config.messageSeverity =
					VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
				config.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
				                     VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
				                     VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
				config.pfnUserCallback = diagnostic;
				config.pUserData = &errors;
				ci.pNext = &config;
				ci.enabledLayerCount = 1;
				ci.ppEnabledLayerNames = &layer;
				ci.enabledExtensionCount = 1;
				ci.ppEnabledExtensionNames = &extension;
			}
			const auto created = vkCreateInstance(&ci, nullptr, &instance);
			if (created != VK_SUCCESS)
				std::cerr << "loader vkCreateInstance returned " << created << '\n';
			vk(created);
			cleanup.jobs.push_back(
				[this]
				{
					vkDestroyInstance(instance, nullptr);
				});
			require(!errors, "Vulkan instance diagnostics");
			if (validation)
			{
				auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
					vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
				auto destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
					vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
				require(create && destroy, "validation extension unavailable");
				VkDebugUtilsMessengerEXT messenger{};
				vk(create(instance, &config, nullptr, &messenger));
				cleanup.jobs.push_back(
					[this, destroy, messenger]
					{
						destroy(instance, messenger, nullptr);
					});
			}
			unsigned n{};
			vk(vkEnumeratePhysicalDevices(instance, &n, nullptr));
			std::vector<VkPhysicalDevice> devices(n);
			vk(vkEnumeratePhysicalDevices(instance, &n, devices.data()));
			for (auto candidate : devices)
			{
				VkPhysicalDeviceFloatControlsProperties fp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FLOAT_CONTROLS_PROPERTIES};
				VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES, &fp};
				VkPhysicalDeviceProperties2 p{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
				vkGetPhysicalDeviceProperties2(candidate, &p);
				const auto& props = p.properties;
				std::string serial;
				for (auto b : id.deviceUUID)
					serial += std::format("{:02x}", b);
				const auto type = props.deviceType;
				const auto hardware =
					type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU || type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
				if (!hardware)
				{
					std::cout << "excluded\t" << serial << "\tsoftware-or-virtual\n";
					continue;
				}
				if (props.apiVersion < VK_API_VERSION_1_2)
				{
					std::cout << "excluded\t" << serial << "\tVulkan-1.2-required\n";
					continue;
				}
				if (!uuid.empty() && uuid != serial)
				{
					std::cout << "excluded\t" << serial << "\tuuid-mismatch\n";
					continue;
				}
				vkGetPhysicalDeviceQueueFamilyProperties(candidate, &n, nullptr);
				std::vector<VkQueueFamilyProperties> families(n);
				vkGetPhysicalDeviceQueueFamilyProperties(candidate, &n, families.data());
				for (unsigned i = 0; i < n; ++i)
				{
					auto& f = families.at(i);
					if (!eligible({serial, hardware, f.queueCount > 0 && (f.queueFlags & VK_QUEUE_COMPUTE_BIT) != 0},
					              uuid))
						continue;
					physical = candidate;
					family = i;
					limits = props.limits;
					bits = timestamps ? f.timestampValidBits : 0;
					std::cout << "device\t" << serial << '\t' << props.deviceName << '\t' << props.driverVersion << '\t'
					          << family << '\t' << bits << '\t' << limits.timestampPeriod << "\n";
					std::cout << "fp32-capabilities\t" << fp.shaderSignedZeroInfNanPreserveFloat32 << '\t'
					          << fp.shaderDenormPreserveFloat32 << '\t' << fp.shaderDenormFlushToZeroFloat32 << '\t'
					          << fp.shaderRoundingModeRTEFloat32 << "\n";
					VkPhysicalDeviceShaderFloat16Int8Features half{
						VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
					VkPhysicalDevice16BitStorageFeatures storage{
						VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, &half};
					VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &storage};
#if defined(VK_KHR_shader_bfloat16)
					VkPhysicalDeviceShaderBfloat16FeaturesKHR bf{
						VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR};
					half.pNext = &bf;
#endif
					vkGetPhysicalDeviceFeatures2(candidate, &features);
					std::cout << "compact-features\tstorage16=" << storage.storageBuffer16BitAccess
					          << "\tfp16=" << half.shaderFloat16 << "\tbf16="
#if defined(VK_KHR_shader_bfloat16)
					          << bf.shaderBFloat16Type
#else
					          << "unknown-sdk"
#endif
					          << "\tpreserve16=" << fp.shaderDenormPreserveFloat16
					          << "\tflush16=" << fp.shaderDenormFlushToZeroFloat16 << "\tnative-test=not-run\n";
					break;
				}
				if (physical)
					break;
				std::cout << "excluded\t" << serial << "\tno-compute-queue\n";
			}
			require(physical != VK_NULL_HANDLE, "no eligible physical Vulkan 1.2 compute device " + uuid);
			vkGetPhysicalDeviceMemoryProperties(physical, &memory);
			const float priority = 1;
			VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, nullptr, 0, family, 1, &priority};
			VkDeviceCreateInfo dc{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
			dc.queueCreateInfoCount = 1;
			dc.pQueueCreateInfos = &q;
			vk(vkCreateDevice(physical, &dc, nullptr, &device));
			cleanup.jobs.push_back(
				[this]
				{
					vkDestroyDevice(device, nullptr);
				});
			vkGetDeviceQueue(device, family, 0, &queue);
			VkCommandPoolCreateInfo pc{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr, 0, family};
			vk(vkCreateCommandPool(device, &pc, nullptr, &pool));
			cleanup.jobs.push_back(
				[this]
				{
					vkDestroyCommandPool(device, pool, nullptr);
				});
			if (bits)
			{
				VkQueryPoolCreateInfo qc{
					VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP, 2, 0};
				vk(vkCreateQueryPool(device, &qc, nullptr, &queries));
				cleanup.jobs.push_back(
					[this]
					{
						vkDestroyQueryPool(device, queries, nullptr);
					});
			}
		}

		auto buffer(Cleanup& scope, VkDeviceSize bytes, std::size_t stride, unsigned shift) -> Buffer
		{
			const auto start = shift * std::max<VkDeviceSize>(limits.minStorageBufferOffsetAlignment, 64);
			Buffer result;
			result.total = start + bytes + 64;
			require(interop::vulkan::check(
						{Resource::storage, start, 0, bytes, result.total, stride, stride, bytes / stride}, limits)
			            .has_value(),
			        "storage limit");
			VkBufferCreateInfo bc{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
			bc.size = result.total;
			bc.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
			           VK_BUFFER_USAGE_TRANSFER_DST_BIT;
			bc.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
			vk(vkCreateBuffer(device, &bc, nullptr, &result.handle));
			scope.jobs.push_back(
				[this, h = result.handle]
				{
					vkDestroyBuffer(device, h, nullptr);
				});
			VkMemoryRequirements req{};
			vkGetBufferMemoryRequirements(device, result.handle, &req);
			result.allocation = req.size;
			unsigned index = 0;
			for (; index < memory.memoryTypeCount; ++index)
			{
				auto flags = memory.memoryTypes[index].propertyFlags;
				if ((req.memoryTypeBits & (1u << index)) && (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
				{
					result.coherent = (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
					break;
				}
			}
			require(index < memory.memoryTypeCount, "host visible memory");
			VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, index};
			vk(vkAllocateMemory(device, &ai, nullptr, &result.memory));
			scope.jobs.insert(scope.jobs.end() - 1,
			                  [this, m = result.memory]
			                  {
								  vkFreeMemory(device, m, nullptr);
							  });
			vk(vkBindBufferMemory(device, result.handle, result.memory, 0));
			void* mapped{};
			vk(vkMapMemory(device, result.memory, 0, VK_WHOLE_SIZE, 0, &mapped));
			scope.jobs.push_back(
				[this, m = result.memory]
				{
					vkUnmapMemory(device, m);
				});
			result.ptr = static_cast<std::byte*>(mapped);
			std::memset(mapped, 0xcd, static_cast<std::size_t>(result.total));
			result.info = {result.handle, start, bytes};
			return result;
		}

		auto execute(const Pipeline& p, std::span<const std::uint32_t> input, std::size_t output_words, unsigned count,
		             Times& t, const Series* series = nullptr, bool xyz = false) -> Words
		{
			const auto passes = series ? series->passes : 1u;
			const auto directions = passes > 1 ? 2u : 1u;
			const auto code = read(p.shader);
			const auto in_stride = verify(p, code, 0, input.size_bytes());
			require(output_words <= limits.maxStorageBufferRange / 4, "output range");
			const auto out_stride = verify(p, code, 1, output_words * 4);
			require(p.group && p.group <= limits.maxComputeWorkGroupSize[0] &&
			            p.group <= limits.maxComputeWorkGroupInvocations,
			        "local size");
			if (!count)
				return {};
			require(!input.empty() && output_words, "empty storage");
			const auto groups = 1u + (count - 1u) / p.group;
			require(groups <= limits.maxComputeWorkGroupCount[0], "dispatch limit");
			const auto setup = Clock::now();
			Cleanup scope;
			auto src = buffer(scope, input.size_bytes(), in_stride, 1);
			auto dst = buffer(scope, xyz ? input.size_bytes() : output_words * 4, out_stride, 2);
			VkDescriptorSetLayoutBinding bindings[2]{};
			for (unsigned i = 0; i < 2; ++i)
				bindings[i] = {p.binding + i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
				               nullptr};
			VkDescriptorSetLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0,
			                                            2, bindings};
			VkDescriptorSetLayout layout{};
			vk(vkCreateDescriptorSetLayout(device, &layout_info, nullptr, &layout));
			scope.jobs.push_back(
				[this, layout]
				{
					vkDestroyDescriptorSetLayout(device, layout, nullptr);
				});
			VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * directions};
			VkDescriptorPoolCreateInfo pool_info{
				VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, directions, 1, &size};
			VkDescriptorPool descriptors{};
			vk(vkCreateDescriptorPool(device, &pool_info, nullptr, &descriptors));
			scope.jobs.push_back(
				[this, descriptors]
				{
					vkDestroyDescriptorPool(device, descriptors, nullptr);
				});
			VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, descriptors, 1,
			                                  &layout};
			VkDescriptorSet sets[2]{};
			for (unsigned d = 0; d < directions; ++d)
			{
				auto& set = sets[d];
				auto from = d ? dst.info : src.info;
				auto to = d ? src.info : dst.info;
				to.range = output_words * 4;
				vk(vkAllocateDescriptorSets(device, &alloc, &set));
				VkWriteDescriptorSet writes[2]{};
				for (unsigned i = 0; i < 2; ++i)
					writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
					             nullptr,
					             set,
					             p.binding + i,
					             0,
					             1,
					             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
					             nullptr,
					             i ? &to : &from,
					             nullptr};
				vkUpdateDescriptorSets(device, 2, writes, 0, nullptr);
			}
			VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
			VkPipelineLayoutCreateInfo plc{
				VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &layout, 1, &range};
			VkPipelineLayout pl{};
			vk(vkCreatePipelineLayout(device, &plc, nullptr, &pl));
			scope.jobs.push_back(
				[this, pl]
				{
					vkDestroyPipelineLayout(device, pl, nullptr);
				});
			VkShaderModuleCreateInfo mod{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size() * 4,
			                             code.data()};
			VkShaderModule module{};
			vk(vkCreateShaderModule(device, &mod, nullptr, &module));
			scope.jobs.push_back(
				[this, module]
				{
					vkDestroyShaderModule(device, module, nullptr);
				});
			VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
			pc.layout = pl;
			pc.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			            nullptr,
			            0,
			            VK_SHADER_STAGE_COMPUTE_BIT,
			            module,
			            "main",
			            nullptr};
			VkPipeline pipeline{};
			vk(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pc, nullptr, &pipeline));
			scope.jobs.push_back(
				[this, pipeline]
				{
					vkDestroyPipeline(device, pipeline, nullptr);
				});
			VkCommandBufferAllocateInfo ac{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
			                               VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
			VkCommandBuffer cmd{};
			vk(vkAllocateCommandBuffers(device, &ac, &cmd));
			scope.jobs.push_back(
				[this, cmd]
				{
					vkFreeCommandBuffers(device, pool, 1, &cmd);
				});
			VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, 0, nullptr};
			vk(vkBeginCommandBuffer(cmd, &begin));
			VkMemoryBarrier upload{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_HOST_WRITE_BIT,
			                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
			vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &upload,
			                     0, nullptr, 0, nullptr);
			vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
			vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &count);
			if (queries)
			{
				vkCmdResetQueryPool(cmd, queries, 0, 2);
				vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queries, 0);
			}
			const bool resident = !p.resident.empty();
			require(!resident || passes == 1, "resident dispatches require fixed buffers");
			const auto dispatches = resident ? p.resident.size() : passes;
			for (std::size_t pass = 0; pass < dispatches; ++pass)
			{
				if (pass)
				{
					constexpr auto access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
					VkMemoryBarrier dependency{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, access, access};
					vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
					                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &dependency, 0, nullptr, 0,
					                     nullptr);
				}
				const auto dispatch = resident ? p.resident[pass] : Dispatch{count, groups};
				require(dispatch.groups && dispatch.groups <= limits.maxComputeWorkGroupCount[0], "dispatch width");
				if (resident)
					vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &dispatch.parameter);
				vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &sets[resident ? 0 : pass % 2],
				                        0, nullptr);
				vkCmdDispatch(cmd, dispatch.groups, 1, 1);
			}
			if (queries)
				vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, 1);
			VkMemoryBarrier download{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
			                         VK_ACCESS_HOST_READ_BIT};
			vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &download,
			                     0, nullptr, 0, nullptr);
			vk(vkEndCommandBuffer(cmd));
			VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
			VkFence fence{};
			vk(vkCreateFence(device, &fc, nullptr, &fence));
			scope.jobs.push_back(
				[this, fence]
				{
					vkDestroyFence(device, fence, nullptr);
				});
			VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
			submit.commandBufferCount = 1;
			submit.pCommandBuffers = &cmd;
			t.setup = micros(setup);
			Words result(output_words), packed(series ? input.size() : 0);
			for (unsigned sample = 0; sample < (series ? series->samples : 1u); ++sample)
			{
				if (sample)
					vk(vkResetFences(device, 1, &fence));
				if (series)
					std::memset(dst.ptr + dst.info.offset, 0xff, output_words * 4);
				const auto exchange = Clock::now();
				if (series)
				{
					series->pack(packed);
					require(packed.size() == input.size(), "series input size");
					input = packed;
					if (xyz)
						std::memcpy(dst.ptr + dst.info.offset + output_words * 4, input.data() + output_words, 48);
				}
				std::memcpy(src.ptr + src.info.offset, input.data(), input.size_bytes());
				src.sync(device, true);
				dst.sync(device, true);
				t.upload = micros(exchange);
				auto start = Clock::now();
				vk(vkQueueSubmit(queue, 1, &submit, fence));
				t.submit = micros(start);
				start = Clock::now();
				const auto status = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
				t.wait = micros(start);
				if (status != VK_SUCCESS)
				{
					vkDeviceWaitIdle(device);
					vk(status);
				}
				auto& final_buffer = passes % 2 ? dst : src;
				start = Clock::now();
				final_buffer.sync(device, false);
				std::memcpy(result.data(), final_buffer.ptr + final_buffer.info.offset, output_words * 4);
				t.read = micros(start);
				t.exchange = micros(exchange);
				if (queries)
				{
					std::uint64_t stamps[2]{};
					vk(vkGetQueryPoolResults(device, queries, 0, 2, sizeof(stamps), stamps, sizeof(stamps[0]),
					                         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
					const auto mask = UINT64_MAX >> (64 - bits);
					t.gpu = static_cast<double>((stamps[1] - stamps[0]) & mask) * limits.timestampPeriod / 1000.;
				}
				auto& other = passes % 2 ? src : dst;
				other.sync(device, false);
				src.guards();
				dst.guards();
				if (xyz)
				{
					for (auto* buf : {&src, &dst})
						require(!std::memcmp(buf->ptr + buf->info.offset + output_words * 4,
						                     input.data() + output_words, 48),
						        "XYZ map modified");
				}
				if (passes == 1)
					require(!std::memcmp(src.ptr + src.info.offset, input.data(), input.size_bytes()),
					        "input modified");
				require(!errors, "validation errors");
				if (series)
					series->check(result, t);
			}
			return result;
		}
	};
	Host::Host(const std::string& uuid, bool validation, bool timestamps) : state(std::make_unique<Impl>())
	{
		state->init(uuid, validation, timestamps);
	}
	Host::~Host() = default;
	auto Host::context() const -> device::Context
	{
		const auto& l = state->limits;
		almond::math::gpu::fft::Limits caps{};
		std::copy_n(l.maxComputeWorkGroupCount, 3, caps.groups.data());
		caps.group_width = std::min(l.maxComputeWorkGroupSize[0], l.maxComputeWorkGroupInvocations);
		caps.local_bytes = l.maxComputeSharedMemorySize;
		caps.contiguous = 2048;
		caps.bindings = std::min(l.maxDescriptorSetStorageBuffers, l.maxPerStageDescriptorStorageBuffers);
		caps.push_bytes = l.maxPushConstantsSize;
		caps.range = l.maxStorageBufferRange;
		caps.alignment = l.minStorageBufferOffsetAlignment;
		VkPhysicalDeviceIDProperties identity{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
		VkPhysicalDeviceProperties2 props{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &identity};
		vkGetPhysicalDeviceProperties2(state->physical, &props);
		std::copy_n(identity.deviceUUID, 16, caps.device.data());
		return {state->physical,
		        state->device,
		        state->queue,
		        state->pool,
		        state->queries,
		        state->family,
		        state->bits,
		        l.timestampPeriod,
		        caps,
		        [this](Cleanup& scope, VkDeviceSize bytes, std::size_t stride, unsigned shift)
		        {
					return state->buffer(scope, bytes, stride, shift);
				}};
	}
	auto Host::run(const Pipeline& p, std::span<const std::uint32_t> input, std::size_t n, unsigned count, Times* times)
		-> Words
	{
		Times measured;
		auto output = state->execute(p, input, n, count, measured);
		if (times)
			*times = measured;
		return output;
	}
	void Host::xyz(const Pipeline& p, unsigned count, const Series& series)
	{
		require(series.passes && series.samples && count <= (UINT32_MAX - 12) / 3, "invalid XYZ extent");
		const auto words = 3ull * count;
		Words storage(words + 12);
		Times t;
		state->execute(p, storage, words, count, t, &series, true);
	}
	void Host::repeat(const Pipeline& p, std::size_t input_words, std::size_t output_words, unsigned count,
	                  const Series& series)
	{
		require(series.passes == 1 && series.samples && count && input_words && output_words, "invalid repeat extent");
		Words storage(input_words);
		Times t;
		state->execute(p, storage, output_words, count, t, &series);
	}
	void Host::finish()
	{
		vk(vkDeviceWaitIdle(state->device));
		require(!state->errors, "validation errors");
	}
} // namespace gpu_tests
