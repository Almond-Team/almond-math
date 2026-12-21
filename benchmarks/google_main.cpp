#include <benchmark/benchmark.h>

void register_batch_benchmarks();
void register_numeric_benchmarks();
void register_cpu_coverage_benchmarks();
#ifdef ALMOND_BATCH_LAB
void register_batch_stages();
namespace batch_lab
{
	void register_candidates();
}
#endif

auto main(int argc, char** argv) -> int
{
	benchmark::Initialize(&argc, argv);
	if (benchmark::ReportUnrecognizedArguments(argc, argv))
	{
		return 1;
	}
#ifndef ALMOND_SPECTRAL_CONTROLS
	register_batch_benchmarks();
	register_numeric_benchmarks();
	register_cpu_coverage_benchmarks();
#endif
#ifdef ALMOND_BATCH_LAB
#ifndef ALMOND_SPECTRAL_CONTROLS
	register_batch_stages();
#endif
	batch_lab::register_candidates();
#endif
	benchmark::RunSpecifiedBenchmarks();
	benchmark::Shutdown();
	return 0;
}
