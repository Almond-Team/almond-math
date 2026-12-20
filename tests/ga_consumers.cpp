#include "runtime_cases.hpp"
#include "test_runner.hpp"

auto main() -> int
{
	using namespace almond::math::tests;
	return run_cases({
		{spin_consumer, "spin_consumer checks failed.\n"},
		{conformal_consumer, "conformal_consumer checks failed.\n"},
		{projective_consumer, "projective_consumer checks failed.\n"},
		{ga_differential, "Geometric derivative checks failed.\n"},
		{ega3_consumer, "EGA-3 consumer checks failed.\n"},
		{pga3_consumer, "PGA-3 consumer checks failed.\n"},
		{cga3_consumer, "CGA-3 consumer checks failed.\n"},
	});
}
