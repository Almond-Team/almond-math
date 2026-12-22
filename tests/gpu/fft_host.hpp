#pragma once
#include <chrono>
#include <cstring>

#include "almond/math/gpu/fft.hpp"
#include "almond/math/interop/vulkan/formats.hpp"
#include "host.hpp"
namespace gpu_tests::device
{
	using Clock = std::chrono::steady_clock;
	inline auto micros(Clock::time_point start) -> double
	{
		return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
	}
	inline void vk(VkResult r, std::source_location where = std::source_location::current())
	{
		require(r == VK_SUCCESS, "Vulkan " + std::to_string(r), where);
	}
	struct Cleanup
	{
		std::vector<std::function<void()>> jobs;
		~Cleanup()
		{
			for (auto i = jobs.rbegin(); i != jobs.rend(); ++i)
				(*i)();
		}
	};
	struct Buffer
	{
		VkBuffer handle{};
		VkDeviceMemory memory{};
		std::byte* ptr{};
		bool coherent{};
		VkDescriptorBufferInfo info{};
		VkDeviceSize total{}, allocation{};
		std::function<void(bool)> transfer;
		void sync(VkDevice device, bool upload) const
		{
			if (transfer)
			{
				transfer(upload);
				return;
			}
			if (coherent)
				return;
			// The entire dedicated allocation is mapped, including the last partial atom.
			VkMappedMemoryRange r{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, memory, 0, VK_WHOLE_SIZE};
			vk(upload ? vkFlushMappedMemoryRanges(device, 1, &r) : vkInvalidateMappedMemoryRanges(device, 1, &r));
		}
		void guards() const
		{
			auto intact = [](const std::byte* start, std::size_t n)
			{
				return std::ranges::all_of(std::span{start, n},
				                           [](auto b)
				                           {
											   return b == std::byte{0xcd};
										   });
			};
			require(intact(ptr, info.offset) &&
			            intact(ptr + info.offset + info.range, total - info.offset - info.range),
			        "storage guard changed");
		}
	};
	using namespace almond::math::gpu::fft;
	struct Context
	{
		VkPhysicalDevice physical;
		VkDevice device;
		VkQueue queue;
		VkCommandPool pool;
		VkQueryPool queries;
		unsigned family, bits;
		float period;
		Limits caps;
		std::function<Buffer(Cleanup&, VkDeviceSize, std::size_t, unsigned)> allocate;
	};
	struct Observation
	{
		Words result;
		unsigned status{};
		std::vector<Times> timings;
		std::vector<std::vector<double>> pass_us;
		VkQueryPool pass_queries{};
		double compile_us{};
		Bytes allocated{}, workspace{};
		unsigned dispatches{}, allocations{};
		std::string_view adapter = "native";
	};
	using Record = std::function<void(VkCommandBuffer)>;
	void replay(const Context&, Cleanup&, Observation&, Clock::time_point, const Buffer& source, const Buffer& target,
	            const Buffer* status, std::span<const unsigned> input, unsigned runs, const Record& record);
#ifdef ALMOND_TEST_VKFFT
	auto vkfft(Context, const Plan&, std::span<const unsigned>, unsigned runs, bool inplace, bool dump = false)
		-> Observation;
#endif
	enum class BlockMode
	{
		specialized,
		generic,
		profile
	};
	auto execute(const Context&, const Path&, const Plan&, std::span<const unsigned> input, unsigned runs = 1,
	             bool inplace = false, bool embedded = false, BlockMode mode = BlockMode::specialized) -> Observation;
} // namespace gpu_tests::device
