#include "fourier.hpp"
#include "google.hpp"

namespace spectral_controls
{
	BENCHMARK_TEMPLATE(measure, Fourier, Phase::prepare)->Name("spectral/fourier/prepare")->UseManualTime();
	BENCHMARK_TEMPLATE(measure, Fourier, Phase::first)->Name("spectral/fourier/first")->UseManualTime();
	BENCHMARK_TEMPLATE(measure, Fourier, Phase::repeat)->Name("spectral/fourier/repeat")->UseManualTime();
	BENCHMARK_TEMPLATE(measure, Fourier, Phase::total)->Name("spectral/fourier/total")->UseManualTime();
} // namespace spectral_controls
