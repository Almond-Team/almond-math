#include "almond/math/gpu/gaussian_splatting.hpp"
#include "almond/math/interop/spirv/inspect.hpp"
#include "fft_host.hpp"
#include "suite.hpp"

namespace gpu_tests
{
	namespace
	{
		namespace gpu = almond::math::gpu;
		namespace gs = gpu::gs;
		using device::Cleanup;
		using device::vk;

		// Validate the actual application interface. The standard two-buffer Host
		// has a different push range and intentionally keeps that check intact.
		auto load_program(const device::Context& context, Cleanup& cleanup, const Path& path, const gs::Pass& pass,
		                  VkPipelineLayout layout) -> VkPipeline
		{
			using namespace almond::math::interop::spirv;
			auto words = read(path);
			const auto stage = Stage::compute;
			std::array<Query, 2> queries{};
			for (unsigned i = 0; i < 2; ++i)
				queries[i] = {stage, "main", 0, i, gpu::Resource::storage, Convention::slang};
			const auto results = inspect_many(words, queries);
			require(results.has_value(), "GS invalid module");
			constexpr auto storage = gpu::Layout::std430;
			for (unsigned i = 0; i < 2; ++i)
			{
				const auto& r = (*results)[i];
				require(r.buffer_count == 2 && r.local_size == std::array{pass.lanes, 1u, 1u}, "GS local size");
				auto record = i ? (pass.write == gs::Slot::output ? gs::Record::view : gs::Record::sample) :
				                  (pass.read == gs::Slot::input ? gs::Record::particle : gs::Record::sample);
				auto block = gpu::record(storage, {gpu::array(gs::field(record), storage)});
				require(compare({gpu::Resource::storage, storage, block}, r).empty(), "GS field layout");
				const auto& pc = r.push_constants;
				require(pc && pc->size == sizeof(gs::Parameters) && pc->members.size() == 5, "GS push constant size");
				for (unsigned j = 0; j < 5; ++j)
				{
					auto& member = pc->members[j];
					require(member.offset == 4 * j && member.bits == 32 && member.rows == (j == 4 ? 4u : 1u) &&
					            member.scalar == ((j == 2 || j == 4) ? gpu::Scalar::fp : gpu::Scalar::uint),
					        "GS push constant member");
				}
			}
			auto dev = context.device;
			VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0, words.size() * 4,
			                              words.data()};
			VkShaderModule module{};
			vk(vkCreateShaderModule(dev, &info, nullptr, &module));
			cleanup.jobs.push_back(
				[dev, module]
				{
					vkDestroyShaderModule(dev, module, nullptr);
				});
			VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
			pc.layout = layout;
			pc.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			            nullptr,
			            0,
			            VK_SHADER_STAGE_COMPUTE_BIT,
			            module,
			            "main",
			            nullptr};
			VkPipeline pipeline{};
			vk(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pc, nullptr, &pipeline));
			cleanup.jobs.push_back(
				[dev, pipeline]
				{
					vkDestroyPipeline(dev, pipeline, nullptr);
				});
			return pipeline;
		}

		auto execute_chain(Suite& suite, const std::string& kind, const gs::Plan& plan, gs::Limits limits,
		                   gs::Parameters params, std::span<const unsigned> input) -> Words
		{
			auto setup = device::Clock::now();
			auto ctx = suite.host.context();
			auto dev = ctx.device;
			Cleanup cleanup;
			std::array<device::Buffer, 3> buffers;
			std::array<gs::Range, 3> ranges;
			for (unsigned i = 0; i < 3; ++i)
			{
				auto& b = buffers[i];
				b = ctx.allocate(cleanup, plan.bytes[i], i ? 48 : 64, i + 1);
				ranges[i] = {i, b.info.offset, b.total};
				b.sync(dev, true);
			}
			require(plan.validate(ranges, limits).has_value(), "GS unsafe ranges");
			VkDescriptorSetLayoutBinding bindings[2]{};
			for (unsigned i = 0; i < 2; ++i)
				bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
			VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr, 0, 2,
			                                   bindings};
			VkDescriptorSetLayout descriptor{};
			vk(vkCreateDescriptorSetLayout(dev, &dl, nullptr, &descriptor));
			cleanup.jobs.push_back(
				[dev, descriptor]
				{
					vkDestroyDescriptorSetLayout(dev, descriptor, nullptr);
				});
			VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4};
			VkDescriptorPoolCreateInfo poolinfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, nullptr, 0, 2, 1, &size};
			VkDescriptorPool pool{};
			vk(vkCreateDescriptorPool(dev, &poolinfo, nullptr, &pool));
			cleanup.jobs.push_back(
				[dev, pool]
				{
					vkDestroyDescriptorPool(dev, pool, nullptr);
				});
			VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(gs::Parameters)};
			VkPipelineLayoutCreateInfo plc{
				VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &descriptor, 1, &range};
			VkPipelineLayout layout{};
			vk(vkCreatePipelineLayout(dev, &plc, nullptr, &layout));
			cleanup.jobs.push_back(
				[dev, layout]
				{
					vkDestroyPipelineLayout(dev, layout, nullptr);
				});
			VkPipeline pipelines[2]{};
			VkDescriptorSet sets[2]{};
			auto dir = suite.root / "precise-column" / kind;
			for (unsigned i = 0; i < 2; ++i)
			{
				const auto& pass = plan.passes[i];
				pipelines[i] = load_program(ctx, cleanup, dir / (std::string(pass.program) + ".spv"), pass, layout);
				VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, pool, 1,
				                                  &descriptor};
				vk(vkAllocateDescriptorSets(dev, &alloc, sets + i));
				for (unsigned slot = 0; slot < 2; ++slot)
				{
					auto index = static_cast<unsigned>(slot ? pass.write : pass.read);
					VkWriteDescriptorSet write{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
					                           nullptr,
					                           sets[i],
					                           slot,
					                           0,
					                           1,
					                           VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
					                           nullptr,
					                           &buffers[index].info,
					                           nullptr};
					vkUpdateDescriptorSets(dev, 1, &write, 0, nullptr);
				}
			}
			device::Observation obs;
			device::replay(
				ctx, cleanup, obs, setup, buffers[0], buffers[2], nullptr, input, 1,
				[&](VkCommandBuffer cmd)
				{
					for (unsigned i = 0; i < plan.count; ++i)
					{
						auto& pass = plan.passes[i];
						auto index = std::min(i, 1u);
						if (pass.dependencies)
						{
							VkMemoryBarrier dependency{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
							                           VK_ACCESS_SHADER_WRITE_BIT,
							                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
							vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
							                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &dependency, 0, nullptr, 0,
							                     nullptr);
						}
						params.eye = pass.eye;
						params.camera = {pass.eye ? .5f : -.5f, 0, 0, 8};
						vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipelines[index]);
						vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &sets[index], 0,
						                        nullptr);
						vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(params), &params);
						vkCmdDispatch(cmd, pass.groups, 1, 1);
						++obs.dispatches;
					}
				});
			for (auto& b : buffers)
			{
				b.sync(dev, false);
				b.guards();
			}
			require(!std::memcmp(buffers[0].ptr + buffers[0].info.offset, input.data(), input.size_bytes()),
			        "modified input");
			const auto& t = obs.timings.front();
			std::cout << "splat-chain\t" << kind << '\t' << params.count << '\t' << obs.dispatches << "\tguards-ok\t"
			          << t.setup << '\t' << t.upload << '\t' << t.submit << '\t' << t.wait << '\t' << t.read << '\t'
			          << (t.gpu ? std::to_string(*t.gpu) : "unavailable") << '\n';
			return obs.result;
		}
	} // namespace

	void splat_chain(Suite& suite, const std::string& kind)
	{
		const auto caps = suite.host.context().caps;
		gs::Limits limits{caps.range, caps.alignment, caps.groups[0], caps.group_width, caps.bindings, caps.push_bytes};
		require(!gs::plan(UINT64_MAX, limits), "overflow accepted");
		auto safe = gs::plan(1, limits).value();
		require(!safe.validate({gs::Range{0, 0, 63}, {1, 0, 48}, {2, 0, 96}}, limits), "short range accepted");
		require(!safe.validate({gs::Range{1, 0, 64}, {1, 0, 48}, {2, 0, 96}}, limits), "overlap accepted");
		for (unsigned n : {0u, 1u, 31u, 32u, 33u, 63u, 64u, 65u, 137u, 257u})
		{
			auto plan = gs::plan(n, limits);
			require(plan.has_value(), "unsupported GS plan");
			if (!n)
			{
				require(!plan->count && plan->bytes == std::array<std::uint64_t, 3>{}, "empty plan");
				std::cout << "splat-chain\t" << kind << "\t0\t0\tempty\n";
				continue;
			}
			std::vector<gs::Particle> input(n);
			for (unsigned i = 0; i < n; ++i)
				input[i] = {{1, 500 + i, i % 7 ? 9u : 8u, 1},
				            {.125f * i, -.25f, i % 5 ? 2.f : -1.f, .75f},
				            {2, .5f, 0, .25f},
				            {1, .5f, .25f, 0}};
			Words data(input.size() * sizeof(gs::Particle) / 4);
			std::memcpy(data.data(), input.data(), data.size() * 4);
			auto words = execute_chain(suite, kind, *plan, limits, {n, 9, .5f, 0, {}}, data);
			std::string domain = kind + "/" + std::to_string(n);
			for (unsigned eye = 0; eye < 2; ++eye)
				for (unsigned i = 0; i < n; ++i)
				{
					bool visible = i % 7 && i % 5;
					double a = visible ? .75 : 0;
					double x = visible ? 4 * (.125 * i + .5 - (eye ? .5 : -.5)) : 0;
					constexpr double sh = .28209479177387814347;
					double expected[] = {1.,     500. + i,          i % 7 ? 9. : 8.,  visible ? 1. : 0.,
					                     x,      visible ? -.5 : 0, i % 5 ? 2. : -1., a,
					                     a * sh, a * sh * .5,       a * sh * .25,     1 - a};
					auto index = eye * n + i;
					for (unsigned c = 0; c < 12; ++c)
					{
						auto word = words[12 * index + c];
						auto value = c < 4 ? double(word) : double(std::bit_cast<float>(word));
						suite.check({"splat-eye-" + std::to_string(c), domain, c < 4 ? Rule::bits : Rule::numeric},
						            index, float(expected[c]), value, expected[c]);
					}
				}
		}
	}
} // namespace gpu_tests
