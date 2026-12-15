#include <benchmark/benchmark.h>

void register_batch_benchmarks();
void register_numeric_benchmarks();
void register_cpu_coverage_benchmarks();

auto main(int argc, char** argv) -> int
{
	benchmark::Initialize(&argc, argv);
	if (benchmark::ReportUnrecognizedArguments(argc, argv))
	{
		return 1;
	}
	register_batch_benchmarks();
	register_numeric_benchmarks();
	register_cpu_coverage_benchmarks();
	benchmark::RunSpecifiedBenchmarks();
	benchmark::Shutdown();
	return 0;
}
