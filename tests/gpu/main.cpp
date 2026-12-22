#include <iomanip>
#include <string_view>

#include "fractal_cases.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	void splat_cases(Suite&);
}
#ifdef ALMOND_TEST_VKFFT
#include "../comparison/providers.hpp"
namespace gpu_tests
{
	void fft_matrix(Suite&, std::string_view);
}
#endif
auto main(int argc, char** argv) -> int
{
	using namespace gpu_tests;
	std::cout << std::setprecision(17);
	try
	{
		require(argc > 1, "provide the directory from tools/gpu/build.ps1");
		std::string uuid;
#ifdef ALMOND_TEST_VKFFT
		std::string_view fft;
#endif
		bool cov = false, xyz = false, sh = false, fractals = false, splats = false;
		bool validation = false, inject = false, timestamps = true, offline = false, external = false, measure = false;
		for (int i = 2; i < argc; ++i)
		{
			std::string_view arg = argv[i];
			if (arg.starts_with("--uuid="))
				uuid = arg.substr(7);
#ifdef ALMOND_TEST_VKFFT
			else if (arg.starts_with("--fft="))
				fft = arg.substr(6);
#endif
			else if (arg == "--validation")
				validation = true;
			else if (arg == "--inject")
				inject = true;
			else if (arg == "--no-timestamps")
				timestamps = false;
			else if (arg == "--offline")
				offline = true;
			else if (arg == "--external")
				external = true;
			else if (arg == "--measure")
				measure = true;
			else if (arg == "--measure-xyz")
				xyz = true;
			else if (arg == "--measure-covariance")
				cov = true;
			else if (arg == "--measure-fractals")
				fractals = true;
			else if (arg == "--measure-sh")
				sh = true;
			else if (arg == "--splats")
				splats = true;
			else
				require(false, "unknown argument");
		}
		require(!splats || !(cov || xyz || sh || fractals || measure || external || offline || inject),
		        "incompatible GS arguments");
		require(!fractals || !(cov || xyz || sh || measure || external || offline || inject),
		        "incompatible orbit measurements");
		require(!(cov || sh || xyz) ||
		            !(measure || external || offline || inject || (xyz && sh) || (cov && (xyz || sh))),
		        "incompatible measurement arguments");
		if (external)
		{
			Host host(uuid, validation, timestamps);
			Words input(257);
			for (unsigned i = 0; i < 257; ++i)
				input[i] = std::bit_cast<unsigned>(static_cast<float>(i));
			for (auto kind : {"source", "ir"})
				for (unsigned size : {32u, 64u})
				{
					Pipeline p{Path{argv[1]} / kind / ("external" + std::to_string(size) + ".spv"), size};
					p.binding = size == 32 ? 3u : 5u;
					auto values = host.run(p, input, 257, 257);
					for (unsigned i = 0; i < 257; ++i)
						require(values[i] == std::bit_cast<unsigned>(static_cast<float>(i * i)), "external client");
				}
			host.finish();
			return 0;
		}
#ifdef ALMOND_TEST_VKFFT
		require(almond::math::tests::pocketfft_control(), "pocketfft reference");
		require(almond::math::tests::vkfft_control(), "VkFFT/glslang provider");
#endif
		comparison_cases();
		xyz_comparison_cases();
		vulkan_cases();
		spirv_cases(argv[1]);
		std::cout << "offline\tcomparisons-and-adapters\tpass\n";
		if (offline)
			return 0;
		Host host(uuid, validation, timestamps);
		Suite suite{host, argv[1], inject};
#ifdef ALMOND_TEST_VKFFT
		if (!fft.empty())
		{
			fft_matrix(suite, fft);
			host.finish();
			std::cout << "completed\tfft\n";
			return 0;
		}
#endif
		if (fractals)
		{
			measure_fractals(suite);
			host.finish();
			std::cout << "completed\tfractals\n";
			return 0;
		}
		if (cov)
		{
			measure_covariance(suite);
			host.finish();
			std::cout << "completed\tcovariance\n";
			return 0;
		}
		if (sh)
		{
			measure_harmonics(suite);
			host.finish();
			std::cout << "completed\tsh\n";
			return 0;
		}
		if (xyz)
		{
			measure_xyz(suite);
			host.finish();
			std::cout << "completed\txyz\n";
			return 0;
		}
		if (measure)
		{
			measurements(suite);
			host.finish();
			std::cout << "completed\tmeasurements\n";
			return 0;
		}
		splat_cases(suite);
		if (splats)
		{
			host.finish();
			std::cout << "completed\tsplats\n";
			return 0;
		}
		transfer_cases(suite);
		numeric_cases(suite);
		foundation_cases(suite);
		linalg_cases(suite);
		transforms_cases(suite);
		camera_cases(suite);
		algebra_cases(suite);
		camera_diff_cases(suite);
		packing_cases(suite);
		color_cases(suite);
		geometry_cases(suite);
		sampling_cases(suite);
		for (auto kind : {"source", "ir"})
		{
			fractal_local(suite, kind);
			fractal_sparse(suite, kind);
			fractal_zoom(suite, kind);
			fractal_flame(suite, kind);
			fractal_spatial(suite, kind);
			fractal_algebra(suite, kind);
			fractal_projection(suite, kind);
			fractal_orbit(suite, kind);
			for (unsigned count : {0u, 1u, 31u, 32u, 33u, 63u, 64u, 65u, 137u, 257u})
				fractal_variation(suite, kind, count);
		}
		harmonic_cases(suite);
		fourier_cases(suite);
		ga_cases(suite);
		host.finish();
		std::cout << "completed\thardware\n";
		return 0;
	}
	catch (const std::exception& e)
	{
		std::cerr << e.what() << '\n';
		return 1;
	}
}
