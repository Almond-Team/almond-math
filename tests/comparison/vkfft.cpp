#include <unordered_map>

#include "../gpu/fft_host.hpp"
#include "providers.hpp"

#if !__has_include(<vkFFT.h>)
#error Run tools/spectral/prepare.ps1 -Names VkFFT to prepare the GPU comparison
#else
// Observe public Vulkan calls in this translation unit only. No edits to VkFFT sources.
namespace
{
	struct Meter
	{
		std::unordered_map<VkDeviceMemory, VkDeviceSize> live;
		VkDeviceSize peak{}, resident{};
		unsigned allocations{}, dispatches{};
	};
	thread_local Meter meter;
	auto tracked_allocate(VkDevice d, const VkMemoryAllocateInfo* ai, const VkAllocationCallbacks* cb,
	                      VkDeviceMemory* mem) -> VkResult
	{
		auto r = vkAllocateMemory(d, ai, cb, mem);
		if (r == VK_SUCCESS)
		{
			meter.allocations++;
			meter.live[*mem] = ai->allocationSize;
			meter.resident += ai->allocationSize;
			meter.peak = std::max(meter.peak, meter.resident);
		}
		return r;
	}
	void tracked_free(VkDevice d, VkDeviceMemory mem, const VkAllocationCallbacks* cb)
	{
		if (auto it = meter.live.find(mem); it != meter.live.end())
		{
			meter.resident -= it->second;
			meter.live.erase(it);
		}
		vkFreeMemory(d, mem, cb);
	}
	void tracked_dispatch(VkCommandBuffer cmd, uint32_t x, uint32_t y, uint32_t z)
	{
		meter.dispatches++;
		vkCmdDispatch(cmd, x, y, z);
	}
} // namespace
#define vkAllocateMemory tracked_allocate
#define vkFreeMemory tracked_free
#define vkCmdDispatch tracked_dispatch
#define VKFFT_BACKEND 0
#include <vkFFT.h>
#undef vkAllocateMemory
#undef vkFreeMemory
#undef vkCmdDispatch
namespace gpu_tests::device
{
	auto vkfft(Context ctx, const Plan& plan, std::span<const unsigned> input, unsigned runs, bool inplace, bool dump)
		-> Observation
	{
		namespace sp = almond::math::spectral;
		auto setup = Clock::now();
		auto d = plan.description();
		auto opts = d.transform;
		const bool inverse = opts.direction == sp::Direction::inverse;
		const bool real = opts.kind != sp::Transform::c2c;
		const bool c2r = opts.kind == sp::Transform::c2r;
		require(opts.normalization == sp::Normalization::backward, "VkFFT normalization");
		require(plan.input_view().stride[0] == 1 && plan.output_view().stride[0] == 1, "nonunit VkFFT stride");
		require(!inplace || runs == 1, "destructive resident replay");
		Observation obs;
		VkFFTApplication app{};
		VkFFTConfiguration c{};
		VkFence fence{};
		Cleanup scope;
		const auto device = ctx.device;
		VkFenceCreateInfo ci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
		vk(vkCreateFence(device, &ci, nullptr, &fence));
		scope.jobs.push_back(
			[device, fence]
			{
				vkDestroyFence(device, fence, nullptr);
			});
		c.keepShaderCode = dump;
		c.printMemoryLayout = dump;
		c.device = &ctx.device;
		c.queue = &ctx.queue;
		c.physicalDevice = &ctx.physical;
		c.fence = &fence;
		c.commandPool = &ctx.pool;
		c.FFTdim = d.shape[2] > 1 ? 3 : d.shape[1] > 1 ? 2 : 1;
		c.numberBatches = d.batch;
		c.performR2C = real;
		c.normalize = inverse;
		c.makeInversePlanOnly = inverse;
		c.makeForwardPlanOnly = !inverse;
		auto allocate = [&](Bytes n, unsigned shift)
		{
			auto b = ctx.allocate(scope, n, 4, shift);
			obs.allocated += b.allocation;
			obs.allocations++;
			b.sync(device, true);
			return b;
		};
		auto source = allocate(input.size_bytes(), 1);
		auto target = inplace ? source : allocate(plan.result().bytes, 2);
		const bool restore = c2r && !inplace && c.FFTdim == 1 && d.shape[0] > 4096;
		auto work = c2r && !inplace ? allocate(input.size_bytes(), restore ? 0 : 3) : target;
		pfUINT srcBytes = source.total, dstBytes = target.total, workBytes = work.total;
		c.buffer = &work.handle;
		c.bufferSize = &workBytes;
		c.bufferOffset = work.info.offset;
		const bool identity = !inplace && !real && d.shape == std::array<U, 3>{1, 1, 1};
		if (restore)
		{
			obs.workspace += input.size_bytes();
			obs.adapter = "padded-scratch";
		}
		else if (!inplace)
		{
			c.isInputFormatted = 1;
			c.inputBuffer = &source.handle;
			c.inputBufferSize = &srcBytes;
			c.inputBufferOffset = source.info.offset;
			if (c2r)
			{
				c.isOutputFormatted = 1;
				c.outputBuffer = &target.handle;
				c.outputBufferSize = &dstBytes;
				c.outputBufferOffset = target.info.offset;
				obs.workspace += input.size_bytes();
			}
		}
		for (unsigned i = 0; i < 3; i++)
		{
			c.size[i] = d.shape[i];
			const unsigned j = i + 1 == c.FFTdim ? 3 : i + 1;
			c.inputBufferStride[i] = plan.input_view().stride[j];
			c.outputBufferStride[i] = plan.output_view().stride[j];
			c.bufferStride[i] = c2r ? c.inputBufferStride[i] : c.outputBufferStride[i];
			if (restore)
				c.inputBufferStride[i] = c.outputBufferStride[i];
		}
		meter = {};
		auto start = Clock::now();
		const auto rc = initializeVkFFT(&app, c);
		require(rc == VKFFT_SUCCESS, getVkFFTErrorString(rc));
		scope.jobs.push_back(
			[&app]
			{
				deleteVkFFT(&app);
			});
		obs.compile_us = micros(start);
		obs.allocated += meter.peak;
		obs.allocations += meter.allocations;
		obs.workspace += meter.resident;
		meter.dispatches = 0;
		replay(
			ctx, scope, obs, setup, source, target, nullptr, input, runs,
			[&](VkCommandBuffer cmd)
			{
				if (restore || identity)
				{
					auto& to = restore ? work : target;
					VkBufferCopy region{source.info.offset, to.info.offset, input.size_bytes()};
					vkCmdCopyBuffer(cmd, source.handle, to.handle, 1, &region);
					if (restore)
					{
						VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
						                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
						vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
						                     0, 1, &barrier, 0, nullptr, 0, nullptr);
					}
					else
						obs.adapter = "identity";
				}
				VkFFTLaunchParams launch{};
				launch.commandBuffer = &cmd;
				auto status = VkFFTAppend(&app, inverse ? 1 : -1, &launch);
				require(status == VKFFT_SUCCESS, getVkFFTErrorString(status));
				if (restore)
				{
					VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT,
					                        VK_ACCESS_TRANSFER_READ_BIT};
					vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
					                     1, &barrier, 0, nullptr, 0, nullptr);
					VkBufferCopy region{work.info.offset, target.info.offset, target.info.range};
					vkCmdCopyBuffer(cmd, work.handle, target.handle, 1, &region);
				}
			});
		require(!identity || !meter.dispatches, "unexpected identity dispatch");
		obs.dispatches = meter.dispatches + (restore ? 2 : identity ? 1 : 0);
		for (auto& b : {source, target, work})
		{
			b.sync(device, false);
			b.guards();
		}
		if (!inplace)
			require(!std::memcmp(source.ptr + source.info.offset, input.data(), input.size_bytes()),
			        "VkFFT changed input");
		return obs;
	}
} // namespace gpu_tests::device

namespace almond::math::tests
{
	auto vkfft_control() -> bool
	{
		if (VkFFTGetVersion() != 10304 || !glslang_initialize_process())
			return false;
		glslang_finalize_process();
		return true;
	}
} // namespace almond::math::tests
#endif
