#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <tuple>

#include "../../examples/gs/gpu.hpp"
#include "../../examples/gs/window.hpp"

namespace
{
	using namespace gs_gpu;
	// Unbinned double-precision reference. No bound from the rasterizer is used.
	auto reference(std::vector<Splat> splats, unsigned width, unsigned height, float threshold)
		-> std::vector<std::array<double, 4>>
	{
		std::stable_sort(splats.begin(), splats.end(),
		                 [](auto& a, auto& b)
		                 {
							 return std::tie(a.depth, a.id) < std::tie(b.depth, b.id);
						 });
		std::vector<std::array<double, 4>> image(width * height);
		for (unsigned y = 0; y < height; ++y)
			for (unsigned x = 0; x < width; ++x)
			{
				auto& pixel = image[y * width + x];
				double t = 1;
				for (auto& s : splats)
				{
					if (s.depth <= 0)
						continue;
					double u = x + .5 - s.x, v = y + .5 - s.y;
					double a = s.alpha * std::exp(-.5 * (s.qxx * u * u + 2 * s.qxy * u * v + s.qyy * v * v));
					if (a < threshold)
						continue;
					pixel[0] += t * a * s.r;
					pixel[1] += t * a * s.g;
					pixel[2] += t * a * s.b;
					t *= 1 - a;
				}
				pixel[3] = 1 - t;
			}
		return image;
	}
	void run(unsigned count, unsigned w, unsigned h, unsigned repeats)
	{
		std::vector<Splat> data;
		unsigned active{};
		constexpr float threshold = 1.f / 255.f;
		for (unsigned i = 0; i < count; ++i)
		{
			const bool hidden = i % 17 == 16;
			const float dx = .5f + float((i * 53 + 7) % w);
			const float dy = .5f + float((i * 19 + 5) % h);
			const float alpha = i % 11 == 10 ? .001f : .375f;
			data.push_back({dx, dy, hidden ? -1.f : float(1 + (23 * i) % 5), alpha, .25f, .0625f, .5f,
			                float(i % 5) * .25f, float(i % 3) * .5f, .125f, count - i});
			if (!hidden && alpha >= threshold)
				++active;
		}
		auto start = std::chrono::steady_clock::now();
		auto expected = reference(data, w, h, threshold);
		auto cpu = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
		for (unsigned trial = 0; trial < repeats; ++trial)
		{
			auto f = render(data, w, h, threshold);
			if (f.visible != active || f.rgba.size() != expected.size())
				throw std::runtime_error("viewer count or framebuffer mismatch");
			double error = 0;
			for (std::size_t i = 0; i < f.rgba.size(); ++i)
				for (unsigned c = 0; c < 4; ++c)
				{
					const double diff = std::abs(f.rgba[i][c] - expected[i][c]);
					if (!std::isfinite(diff) || diff > 1e-5)
						throw std::runtime_error("viewer pixel " + std::to_string(i) + " channel " + std::to_string(c) +
						                         " mismatch " + std::to_string(f.rgba[i][c]) + " vs " +
						                         std::to_string(expected[i][c]));
					error = std::max(error, diff);
				}
			std::cout << f.device << '\t' << count << '\t' << w << '\t' << h << '\t' << active << '\t' << trial << '\t'
			          << cpu << '\t' << f.setup_us << '\t' << f.upload_us << '\t' << f.submit_us << '\t' << f.sort_us
			          << '\t' << f.bin_us << '\t' << f.raster_us << '\t' << f.gpu_us << '\t' << f.wait_us << '\t'
			          << f.read_us << '\t' << f.frame_us << '\t' << error << '\n';
		}
	}
} // namespace

auto main(int argc, char** argv) -> int
{
	try
	{
		std::cout << "gpu\tcount\twidth\theight\tvisible\trepeat\tref_us\tsetup_us\tupload_us\tsubmit_us\tsort_us\t"
					 "bin_us\traster_us\tgpu_us\twait_us\tread_us\tframe_us\tmax_error\n";
		run(0, 17, 13, 1);
		run(1, 17, 13, 1);
		run(33, 47, 37, 2);
		run(137, 127, 83, 7);
		run(1025, 320, 180, 7);
		if (argc == 2)
		{
			std::ofstream out(argv[1]);
			out << "repeat\twidth\theight\tframe_us\talpha_sum\tdetails\n";
			demo::Controls controls;
			double reference_mass{};
			for (unsigned i = 0; i < 7; ++i)
			{
				const auto start = std::chrono::steady_clock::now();
				const auto frame = demo::draw(controls);
				const auto us =
					std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
				double mass{};
				for (auto pixel : frame.rgba)
					mass += pixel[3];
				if (!(mass > 0) || (i && mass != reference_mass))
					throw std::runtime_error("viewer frames disagree");
				reference_mass = mass;
				out << i << '\t' << frame.width << '\t' << frame.height << '\t' << us << '\t' << mass << '\t'
				    << frame.info << '\n';
			}
			if (!out.flush())
				throw std::runtime_error("missing viewer frame report");
		}
		return 0;
	}
	catch (const std::exception& e)
	{
		std::cerr << e.what() << '\n';
		return 1;
	}
}
