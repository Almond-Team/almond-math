#include <map>

#include "../../examples/fft_chain.hpp"
#include "almond/math/interop/spirv/inspect.hpp"
#include "fft_host.hpp"
namespace gpu_tests::device
{
	namespace
	{
		constexpr auto elapsed(std::uint64_t begin, std::uint64_t end, unsigned bits, double period)
			-> std::optional<double>
		{
			if (!bits || bits > 64 || !(period > 0))
				return {};
			return double((end - begin) & (UINT64_MAX >> (64 - bits))) * period / 1000.;
		}
		static_assert(!elapsed(0, 1, 0, 1) && !elapsed(0, 1, 65, 1) && !elapsed(0, 1, 32, 0));
		static_assert(elapsed(254, 2, 8, 500) == 2 && elapsed(UINT64_MAX, 0, 64, 1000) == 1);
		auto checked_module(const Context& ctx, Cleanup& scope, const Path& file, bool local, unsigned lanes = 64)
			-> VkShaderModule
		{
			namespace gpu = almond::math::gpu;
			using namespace almond::math::interop::spirv;
			const auto code = read(file);
			// Reuse only an exact, already validated binary of the same interface.
			// Shader modules and pipelines are still created for every plan.
			static thread_local std::array<Words, 4> validated;
			auto& previous = validated[lanes == 256 ? (local ? 2 : 3) : local ? 1 : 0];
			if (previous != code)
			{
				constexpr unsigned count = 4;
				std::array<Query, count> queries{};
				for (unsigned i = 0; i < count; ++i)
					queries[i] = {Stage::compute, "main", 0, i, gpu::Resource::storage, Convention::slang};
				auto results = inspect_many(code, queries);
				require(results.has_value(), results ? "" : results.error().detail);
				for (unsigned binding = 0; binding < count; binding++)
				{
					const auto* r = &(*results)[binding];
					require(r->buffer_count == count && r->local_size == std::array{lanes, 1u, 1u}, "FFT bindings");
					const auto& push = r->push_constants;
					require(push && push->size == sizeof(Parameters) && push->members.size() == 24, "FFT push size");
					for (unsigned i = 0; i < 24; i++)
						require(push->members[i].bits == 32 && push->members[i].offset == 4uz * i &&
						            push->members[i].scalar == gpu::Scalar::uint,
						        "FFT push member");
					const bool pair = (local && binding < 2) || binding == 2;
					const auto format =
						pair ? gpu::Format{gpu::Layout::std430, 2}.field() : gpu::Format{}.field(gpu::Scalar::uint);
					const auto block = gpu::record(gpu::Layout::std430, {gpu::array(format, gpu::Layout::std430)});
					require(compare({gpu::Resource::storage, gpu::Layout::std430, block}, *r).empty(),
					        "FFT descriptor format");
				}
				previous = code;
			}
			const auto device = ctx.device;
			VkShaderModuleCreateInfo mod{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, code.size() * 4,
			                             code.data()};
			VkShaderModule module{};
			vk(vkCreateShaderModule(device, &mod, nullptr, &module));
			scope.jobs.push_back(
				[device, module]
				{
					vkDestroyShaderModule(device, module, nullptr);
				});
			return module;
		}
		auto pipeline_for(VkDevice device, Cleanup& scope, VkShaderModule module, VkPipelineLayout layout,
		                  const VkSpecializationInfo* constants = nullptr) -> VkPipeline
		{
			VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
			pc.layout = layout;
			pc.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			            nullptr,
			            0,
			            VK_SHADER_STAGE_COMPUTE_BIT,
			            module,
			            "main",
			            constants};
			VkPipeline pipeline{};
			vk(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &pc, nullptr, &pipeline));
			scope.jobs.push_back(
				[device, pipeline]
				{
					vkDestroyPipeline(device, pipeline, nullptr);
				});
			return pipeline;
		}
		auto mask(Access a) -> VkAccessFlags
		{
			return a == Access::write ? VK_ACCESS_SHADER_WRITE_BIT :
			       a == Access::read  ? VK_ACCESS_SHADER_READ_BIT :
			                            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
		}
	} // namespace
	void replay(const Context& ctx, Cleanup& scope, Observation& obs, Clock::time_point setup, const Buffer& source,
	            const Buffer& target, const Buffer* status, std::span<const unsigned> input, unsigned runs,
	            const Record& record)
	{
		const auto device = ctx.device;
		const bool inplace = source.handle == target.handle;
		auto pool = ctx.pool;
		VkCommandBufferAllocateInfo ac{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr, pool,
		                               VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1};
		VkCommandBuffer cmd{};
		vk(vkAllocateCommandBuffers(device, &ac, &cmd));
		scope.jobs.push_back(
			[device, pool, cmd]
			{
				vkFreeCommandBuffers(device, pool, 1, &cmd);
			});
		VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
		vk(vkBeginCommandBuffer(cmd, &begin));
		const auto queries = ctx.queries;
		VkMemoryBarrier upload{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_HOST_WRITE_BIT,
		                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT |
		                           VK_ACCESS_TRANSFER_WRITE_BIT};
		vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT,
		                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &upload, 0,
		                     nullptr, 0, nullptr);
		if (queries)
		{
			vkCmdResetQueryPool(cmd, queries, 0, 2);
			vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queries, 0);
		}
		if (obs.pass_queries)
		{
			vkCmdResetQueryPool(cmd, obs.pass_queries, 0, obs.dispatches + 1);
			vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, obs.pass_queries, 0);
		}
		record(cmd);
		if (queries)
			vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, 1);
		VkMemoryBarrier download{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
		                         VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
		vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
		                     VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &download, 0, nullptr, 0, nullptr);
		vk(vkEndCommandBuffer(cmd));
		VkFenceCreateInfo fc{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
		VkFence fence{};
		vk(vkCreateFence(device, &fc, nullptr, &fence));
		scope.jobs.push_back(
			[device, fence]
			{
				vkDestroyFence(device, fence, nullptr);
			});
		VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
		submit.commandBufferCount = 1;
		submit.pCommandBuffers = &cmd;
		obs.result.resize(target.info.range / 4);
		obs.timings.resize(runs);
		const double setup_time = micros(setup);
		for (unsigned i = 0; i < runs; i++)
		{
			auto& t = obs.timings[i];
			t.setup = i ? 0 : setup_time;
			if (i)
				vk(vkResetFences(device, 1, &fence));
			const auto exchange = Clock::now();
			const bool exchange_sample = !i || (runs == 33 && i >= 18);
			if (exchange_sample || inplace)
			{
				std::memcpy(source.ptr + source.info.offset, input.data(), input.size_bytes());
				source.sync(device, true);
				t.upload = micros(exchange);
			}
			auto start = Clock::now();
			vk(vkQueueSubmit(ctx.queue, 1, &submit, fence));
			t.submit = micros(start);
			start = Clock::now();
			auto rc = vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX);
			t.wait = micros(start);
			if (rc != VK_SUCCESS)
			{
				vkDeviceWaitIdle(device);
				vk(rc);
			}
			if (exchange_sample || i == runs - 1 || (runs == 33 && i == 17))
			{
				start = Clock::now();
				if (status)
				{
					status->sync(device, false);
					std::memcpy(&obs.status, status->ptr + status->info.offset, 4);
				}
				target.sync(device, false);
				std::memcpy(obs.result.data(), target.ptr + target.info.offset, target.info.range);
				t.read = micros(start);
			}
			t.exchange = micros(exchange);
			if (queries)
			{
				std::uint64_t stamps[2]{};
				vk(vkGetQueryPoolResults(device, queries, 0, 2, sizeof(stamps), stamps, sizeof(stamps[0]),
				                         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
				t.gpu = elapsed(stamps[0], stamps[1], ctx.bits, ctx.period);
				if (obs.pass_queries && i >= 3)
				{
					std::vector<std::uint64_t> split(obs.dispatches + 1);
					vk(vkGetQueryPoolResults(device, obs.pass_queries, 0, obs.dispatches + 1,
					                         split.size() * sizeof(split[0]), split.data(), sizeof(split[0]),
					                         VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
					for (unsigned j = 0; j < obs.dispatches; ++j)
						obs.pass_us[j].push_back(elapsed(split[j], split[j + 1], ctx.bits, ctx.period).value());
				}
			}
		}
	}
	auto execute(const Context& ctx, const Path& dir, const Plan& plan, std::span<const unsigned> input, unsigned runs,
	             bool inplace, bool embedded, BlockMode mode) -> Observation
	{
		auto setup = Clock::now();
		require(runs > 0 && input.size_bytes() == plan.lifetime(Slot::input).bytes, "FFT input size");
		Cleanup scope;
		Observation obs;
		std::array<Buffer, 6> buffers{};
		Bindings actual{};
		const auto device = ctx.device;
		for (unsigned i = 0; i < 6; i++)
		{
			auto& b = buffers[i];
			const auto bytes = plan.lifetime(Slot(i)).bytes;
			if (!bytes)
				continue;
			if (inplace && i == 1)
				b = buffers[0];
			else
			{
				b = ctx.allocate(scope, bytes, 4, i + 1);
				obs.allocated += b.allocation;
				++obs.allocations;
			}
			actual[i] = {inplace && i == 1 ? 0u : i, b.info.offset, b.info.range};
		}
		require(plan.validate(actual, ctx.caps).has_value(), "incompatible bindings");
		auto at = [&](Slot slot) -> Buffer&
		{
			return buffers[static_cast<unsigned>(slot)];
		};
		auto data = [&](Slot s)
		{
			return at(s).ptr + at(s).info.offset;
		};
		std::memcpy(data(Slot::tables), plan.tables().data(), plan.tables().size_bytes());
		for (auto& b : buffers)
			if (b.handle)
				b.sync(device, true);
		VkDescriptorSetLayoutBinding bindings[4]{};
		for (unsigned i = 0; i < 4; i++)
			bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
		VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 4,
		                                   bindings};
		VkDescriptorSetLayout dl{};
		vk(vkCreateDescriptorSetLayout(device, &li, nullptr, &dl));
		scope.jobs.push_back(
			[device, dl]
			{
				vkDestroyDescriptorSetLayout(device, dl, nullptr);
			});
		const auto steps = static_cast<U>(plan.passes().size());
		VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4 * (steps + 2)};
		VkDescriptorPoolCreateInfo pool_info{
			VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, steps + 2, 1, &size};
		VkDescriptorPool descriptors{};
		vk(vkCreateDescriptorPool(device, &pool_info, nullptr, &descriptors));
		scope.jobs.push_back(
			[device, descriptors]
			{
				vkDestroyDescriptorPool(device, descriptors, nullptr);
			});
		VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, descriptors, 1, &dl};
		VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Parameters)};
		VkPipelineLayoutCreateInfo plc{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &dl, 1, &range};
		VkPipelineLayout pl{};
		vk(vkCreatePipelineLayout(device, &plc, nullptr, &pl));
		scope.jobs.push_back(
			[device, pl]
			{
				vkDestroyPipelineLayout(device, pl, nullptr);
			});
		auto compile = Clock::now();
		VkShaderModule narrow{}, wide{}, single{};
		std::map<std::array<U, 7>, VkPipeline> local;
		for (auto& pass : plan.passes())
			if (pass.kernel == Kernel::stockham || pass.kernel == Kernel::short_line)
			{
				const auto large = pass.workgroup_size == 256;
				const bool one = pass.kernel == Kernel::short_line;
				auto& blocks = one ? single : large ? wide : narrow;
				if (!blocks)
					blocks = checked_module(ctx, scope,
					                        dir / (one   ? "fft_short.spv" :
					                               large ? "fft_wide.spv" :
					                                       "fft_blocks.spv"),
					                        !one, pass.workgroup_size);
				const auto key = pass.block_constants();
				if (local.contains(key))
					continue;
				std::array<VkSpecializationMapEntry, 7> entries{};
				for (U i = 0; i < entries.size(); i++)
					entries[i] = {i, i * 4u, 4};
				const VkSpecializationInfo constants{static_cast<U>(entries.size()), entries.data(), sizeof(key),
				                                     key.data()};
				local.emplace(
					key, pipeline_for(device, scope, blocks, pl, mode == BlockMode::generic ? nullptr : &constants));
			}
		VkShaderModule module{};
		std::map<Kernel, VkPipeline> transfer;
		std::array<VkSpecializationMapEntry, 5> transfer_entries{};
		for (U i = 0; i < transfer_entries.size(); ++i)
			transfer_entries[i] = {i, i * 4u, 4};
		for (const auto& pass : plan.passes())
		{
			if (pass.kernel == Kernel::stockham || pass.kernel == Kernel::short_line || transfer.contains(pass.kernel))
				continue;
			if (!module)
				module = checked_module(ctx, scope, dir / "fft_transfer.spv", false);
			const auto key = pass.transfer_constants();
			const VkSpecializationInfo constants{static_cast<U>(transfer_entries.size()), transfer_entries.data(),
			                                     sizeof(key), key.data()};
			transfer.emplace(pass.kernel, pipeline_for(device, scope, module, pl,
			                                           mode == BlockMode::generic ? nullptr : &constants));
		}
		obs.compile_us = micros(compile);
		if (mode == BlockMode::profile)
		{
			require(!embedded && ctx.queries && ctx.bits, "pass timestamps unavailable");
			VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
			info.queryType = VK_QUERY_TYPE_TIMESTAMP;
			info.queryCount = steps + 1;
			vk(vkCreateQueryPool(device, &info, nullptr, &obs.pass_queries));
			scope.jobs.push_back(
				[device, q = obs.pass_queries]
				{
					vkDestroyQueryPool(device, q, nullptr);
				});
			obs.pass_us.resize(steps);
		}
		obs.dispatches = steps;
		obs.workspace = plan.workspace_bytes();
		Buffer source = at(Slot::input), target = at(plan.result().slot), ready = at(Slot::status);
		if (embedded)
		{
			require(!inplace && plan.description().transform == almond::math::spectral::Options{} &&
			            plan.description().shape[1] == 1 && plan.description().shape[2] == 1 &&
			            plan.description().batch == 1 && plan.input_view().stride[0] == 1 &&
			            plan.output_view().stride[0] == 1,
			        "embedded dense C2C");
			source = ctx.allocate(scope, input.size_bytes(), 4, 1);
			target = ctx.allocate(scope, input.size_bytes(), 4, 2);
			ready = ctx.allocate(scope, 4, 4, 3);
			std::memset(ready.ptr + ready.info.offset, 0, 4);
			ready.sync(device, true);
			target.sync(device, true);
			obs.dispatches += 2;
			obs.allocations += 3;
			obs.allocated += source.allocation + target.allocation + ready.allocation;
		}
		replay(
			ctx, scope, obs, setup, source, target, &at(Slot::status), input, runs,
			[&](VkCommandBuffer cmd)
			{
				auto dispatch = [&](const Pass& pass, const Buffer& src, const Buffer& dst, const Buffer& flag)
				{
					const VkDescriptorBufferInfo* info[]{&src.info, &dst.info, &at(Slot::tables).info, &flag.info};
					VkDescriptorSet set{};
					vk(vkAllocateDescriptorSets(device, &alloc, &set));
					VkWriteDescriptorSet writes[4]{};
					for (unsigned j = 0; j < 4; j++)
						writes[j] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set,     j,      0, 1,
						             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,      nullptr, info[j], nullptr};
					vkUpdateDescriptorSets(device, 4, writes, 0, nullptr);
					vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
					                  (pass.kernel == Kernel::stockham || pass.kernel == Kernel::short_line) ?
					                      local.at(pass.block_constants()) :
					                      transfer.at(pass.kernel));
					vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Parameters), &pass.params);
					vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, nullptr);
					vkCmdDispatch(cmd, pass.grid[0], pass.grid[1], pass.grid[2]);
				};
				auto record = [&](const Pass& pass)
				{
					dispatch(pass, at(pass.bindings[0].slot), at(pass.bindings[1].slot), at(Slot::status));
				};
				auto transition = [&](const Edge& edge)
				{
					auto& b = at(edge.slot);
					VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
					                              nullptr,
					                              mask(edge.before),
					                              mask(edge.after),
					                              VK_QUEUE_FAMILY_IGNORED,
					                              VK_QUEUE_FAMILY_IGNORED,
					                              b.handle,
					                              b.info.offset,
					                              edge.bytes};
					vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
					                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);
				};
				if (embedded)
				{
					almond::math::examples::spectrum_chain(plan, record, transition,
					                                       [&](const Pass& pass, bool before)
					                                       {
															   if (before)
																   dispatch(pass, source, at(Slot::input), ready);
															   else
																   dispatch(pass, at(plan.result().slot), target,
																            at(Slot::status));
														   });
				}
				else
					for (unsigned index = 0; index < steps; index++)
					{
						for (auto edge : plan.dependencies())
							if (edge.to == index && edge.from != Edge::external)
								transition(edge);
						record(plan.passes()[index]);
						if (obs.pass_queries)
							vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, obs.pass_queries, index + 1);
					}
			});
		if (embedded)
			for (auto b : {source, target, ready})
			{
				b.sync(device, false);
				b.guards();
			}
		for (auto& b : buffers)
			if (b.handle)
			{
				b.sync(device, false);
				b.guards();
			}
		if (!inplace)
			require(!std::memcmp(source.ptr + source.info.offset, input.data(), input.size_bytes()),
			        "modified FFT input");
		require(!std::memcmp(data(Slot::tables), plan.tables().data(), plan.tables().size_bytes()),
		        "modified FFT tables");
		obs.pass_queries = {};
		return obs;
	}
} // namespace gpu_tests::device
