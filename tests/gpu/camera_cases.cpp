#include <numeric>

#include "almond/math/geometry/screen_ray.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	namespace
	{
		namespace g = almond::math::geometry;
		namespace la = almond::math::linalg;
		template <unsigned Bits>
		void cameras(Suite& s, const Words& output)
		{
			constexpr bool left = Bits & 1, reverse = Bits & 4;
			constexpr g::ClipConvention c{left ? g::Handedness::left : g::Handedness::right,
			                              Bits & 2 ? g::DepthRange::negative_one_to_one : g::DepthRange::zero_to_one,
			                              reverse ? g::DepthOrder::reverse : g::DepthOrder::forward};
			using View = g::frame::View;
			using Screen = g::ScreenFrame<c, View>;
			for (unsigned i = Bits; i < 128; i += 8)
			{
				const bool down = i & 8, integer = i & 16, ortho = i & 32;
				const float z = left ? 1.f : -1.f;
				const auto y = down ? g::ScreenY::down : g::ScreenY::up;
				const g::Viewport<float> viewport{10, 20, 800, 600, y};
				const g::CameraIntrinsics<float> intrinsics{
					400, 300, 310, 220,
					800, 600, y,   integer ? g::PixelCenters::integer : g::PixelCenters::half_integer};
				const auto proj = ortho ? g::orthographic<c>(g::Frustum<float>{-2, 2, -1, 1, 1, 10}) :
				                          g::perspective_intrinsics<c>(intrinsics, 1.f, 10.f);
				require(proj.has_value());
				const auto screen =
					g::project(*proj, g::Point<float, View>{la::make_vec<float, View>(0.f, 0.f, 4 * z)}, viewport);
				require(screen.has_value());
				auto check = [&](unsigned j, double cpu, double ref)
				{
					s.check({"camera", "flags=" + std::to_string(i)}, j, cpu,
					        std::bit_cast<float>(output.at(i * 48 + j)), ref);
				};
				auto depth = ortho ? 1. / 3 : 5. / 6;
				if (reverse)
					depth = 1 - depth;
				const float cx = ortho ? 410.f : 320.f + (integer ? .5f : 0.f),
							cy = ortho ? 320.f : 240.f + (integer ? .5f : 0.f);
				check(0, screen->coordinates()[0], cx);
				check(1, screen->coordinates()[1], cy);
				check(2, screen->coordinates()[2], depth);
				check(3, reverse, reverse);
				check(4, !reverse, !reverse);
				check(5, *g::view_z(*proj, screen->coordinates()[2]), 4 * z);
				check(6, *g::linear_depth(*proj, screen->coordinates()[2]), 4);
				const auto back = g::unproject(*g::prepare_reconstruction(*proj), *screen, viewport);
				const auto pixel = la::make_vec<float, Screen>(311.5f + static_cast<float>(i >> 6), 263.5f);
				const auto ray = g::screen_ray(*proj, pixel, viewport);
				require(back && ray);
				double x = (pixel[0] - cx) / (ortho ? 200. : 400.);
				double dy = (pixel[1] - cy) * (down ? -1. : 1.) / 300.;
				Direction origin{ortho ? x : 0, ortho ? dy : 0, ortho ? z : 0};
				Direction direction{ortho ? 0 : x, ortho ? 0 : dy, z};
				double length = std::hypot(direction[0], direction[1], direction[2]);
				for (unsigned j = 0; j < 3; ++j)
				{
					check(j + 7, back->coordinates()[j], j == 2 ? 4 * z : 0);
					check(j + 10, ray->origin().coordinates()[j], origin[j]);
					check(j + 13, ray->axis().direction().coordinates()[j], direction[j] / length);
				}
				auto projected = g::project(*proj, *ray->at(3.f), viewport);
				check(16, projected->coordinates()[0], pixel[0]);
				check(17, projected->coordinates()[1], pixel[1]);
				constexpr std::array<unsigned, 5> statuses{0, 9, 2, 5, 1};
				for (unsigned j = 0; j < 5; ++j)
					require(output.at(i * 48 + 19 + j) == statuses[j], "camera status");
			}
			if constexpr (Bits < 7)
				cameras<Bits + 1>(s, output);
		}
	} // namespace
	void camera_cases(Suite& s)
	{
		Words flags(128);
		std::iota(flags.begin(), flags.end(), 0);
		for (auto kind : {"source", "ir"})
		{
			auto output = s.run({s.root / "precise-column" / kind / "camera.spv"}, flags, 128uz * 48, 128);
			cameras<0>(s, output);
			constexpr std::array<double, 16> expected{3,       1, -4,        .5,  1. / 3,   0, -2. / 3, 1,
			                                          50. / 9, 6, 3290. / 9, 270, 25. / 27, 1, 1,       .5};
			constexpr g::ClipConvention c{g::Handedness::right, g::DepthRange::zero_to_one, g::DepthOrder::forward};
			auto p = g::perspective<c>(g::Frustum<float>{-1, 2, -1, 1, 1, 10});
			const g::Point<float, g::frame::View> pos{la::make_vec<float, g::frame::View>(2.f, 1.f, -6.f)};
			auto clip = g::to_clip(*p, pos);
			auto screen = g::project(*p, pos, {10, 20, 800, 600, g::ScreenY::down});
			for (unsigned j = 0; j < 16; ++j)
			{
				double cpu = expected[j];
				if (j >= 6 && j < 10)
					cpu = clip[j - 6];
				if (j >= 10 && j < 13)
					cpu = screen->coordinates()[j - 10];
				s.check({"pipeline", "graphics_pipeline"}, j, cpu, std::bit_cast<float>(output[24 + j]), expected[j]);
			}
		}
	}
} // namespace gpu_tests
