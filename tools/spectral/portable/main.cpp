#include <iomanip>

#include "../../../tests/comparison/providers.hpp"
#include "../../../tests/gpu/suite.hpp"

namespace gpu_tests
{
	void fft_matrix(Suite&, std::string_view);
}

int main(int argc, char** argv)
try
{
	using namespace gpu_tests;
	std::cout << std::setprecision(17);
	require(almond::math::tests::vkfft_control() && almond::math::tests::pocketfft_control(), "reference controls");
	Host host(argc > 1 ? argv[1] : "", false, true);
	Suite suite{host, "."};
	const std::string_view mode = argc > 2 ? argv[2] : "forward";
	require(mode == "forward" || mode == "reverse" || mode == "real-lines", "unknown mode");
	fft_matrix(suite, mode == "real-lines" ? mode : mode == "reverse" ? "portable-reverse" : "portable");
	host.finish();
	std::cout << "completed\tfft\n";
}
catch (const std::exception& e)
{
	std::cerr << e.what() << '\n';
	return 1;
}
