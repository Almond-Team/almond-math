#include "google.hpp"
#include "sampling.hpp"

namespace spectral_controls
{
	BENCHMARK_TEMPLATE(measure, Sampling, Phase::prepare)->Name("spectral/sampling/prepare")->UseManualTime();
	BENCHMARK_TEMPLATE(measure, Sampling, Phase::first)->Name("spectral/sampling/first")->UseManualTime();
	BENCHMARK_TEMPLATE(measure, Sampling, Phase::repeat)->Name("spectral/sampling/repeat")->UseManualTime();
	BENCHMARK_TEMPLATE(measure, Sampling, Phase::total)->Name("spectral/sampling/total")->UseManualTime();
} // namespace spectral_controls
