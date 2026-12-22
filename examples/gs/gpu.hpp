#pragma once

#include <array>
#include <span>
#include <string>
#include <vector>

namespace gs_gpu
{
	/// Signed screen coordinates use pixel centres (i+.5,j+.5), depth is positive
	/// towards the scene. The off-diagonal coefficient is stored once.
	struct Splat
	{
		float x, y, depth, alpha;
		float qxx, qxy, qyy;
		float r, g, b;
		unsigned id;
	};
	struct Frame
	{
		/// Top-left origin. Premultiplied linear RGB over transparent black,
		/// rgba[3] = 1 - T, where T is the remaining transmittance.
		std::vector<std::array<float, 4>> rgba;
		unsigned visible{};
		// Microseconds. Negative device times indicate unavailable timestamps.
		double sort_us = -1, bin_us = -1, raster_us = -1, upload_us{}, read_us{}, frame_us{};
		double setup_us{}, submit_us{}, wait_us{}, gpu_us = -1;
		std::string device;
	};
	/// Front-to-back depth order, ties resolved by ID then input row.
	/// Include samples with alpha*weight >= threshold. No early termination.
	[[nodiscard]] auto render(std::span<const Splat> splats, unsigned width, unsigned height,
	                          float threshold = 1.f / 255.f) -> Frame;
} // namespace gs_gpu
