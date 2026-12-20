#include "runtime_cases.hpp"
#include "test_runner.hpp"

auto main() -> int
{
	using namespace almond::math::tests;
	return run_cases({
		{ga_differential, "Geometric derivative checks failed.\n"},
		{ega3_consumer, "EGA-3 consumer checks failed.\n"},
		{pga3_consumer, "PGA-3 consumer checks failed.\n"},
		{cga3_consumer, "CGA-3 consumer checks failed.\n"},
	});
}
