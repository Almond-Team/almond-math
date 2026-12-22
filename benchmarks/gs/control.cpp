#include <array>
#include <cstdio>

#include "cost.hpp"
int main()
{
	gs_bench::Meter meter;
	gs_bench::Work work;
	std::array<float, 256> data{};
	for (size_t i = 0; i < data.size(); ++i)
		data[i] = float(i);
	auto ns = gs_bench::elapsed_ns(
		[&]
		{
			std::pmr::vector<float> output(&meter);
			output.resize(data.size());
			for (size_t i = 0; i < data.size(); ++i)
			{
				output[i] = data[i] * 2.f;
				++work.rows;
				++work.operations;
				work.read_bytes += sizeof(data[i]);
				work.written_bytes += sizeof(output[i]);
			}
			if (output.back() != 510.f)
				std::abort();
		});
	std::printf("ns,allocations,peak_bytes,rows,operations,read_bytes,written_bytes\n%lld,%zu,%zu,%zu,%zu,%zu,%zu\n",
	            static_cast<long long>(ns), meter.calls, meter.peak, work.rows, work.operations, work.read_bytes,
	            work.written_bytes);
	return !(meter.calls == 1 && meter.live == 0 && meter.peak == sizeof(data) && work.rows == 256 &&
	         work.operations == 256 && work.read_bytes == 1024 && work.written_bytes == 1024);
}
