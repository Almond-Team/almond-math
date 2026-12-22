#pragma once
#include <algorithm>
#include <stdexcept>
#include <tuple>

#include "almond/math/gs.hpp"
#include "gpu.hpp"
#include "window.hpp"

namespace demo
{
	using namespace almond::math;
	using namespace almond::math::gs;
	using P = geometry::Point<float>;
	using D = geometry::Displacement<float>;
	using Dir = geometry::Direction<float>;
	using V = linalg::Vec3<float>;
	using Color = std::array<float, 3>;
	using G = Geometry<float>;
	using S = Splat<float>;
	using Pixel = std::array<float, 4>;
	inline V vec(float x, float y, float z)
	{
		return linalg::make_vec(x, y, z);
	}
	inline S object(unsigned id, V pos, V radii, float opacity, Color color)
	{
		return {id, {P{pos}, linalg::diagonal(radii)}, opacity, color};
	}
	inline void require(bool valid, const char* why)
	{
		if (!valid)
			throw std::runtime_error(why);
	}
	inline constexpr geometry::ClipConvention clip{geometry::Handedness::left, geometry::DepthRange::zero_to_one,
	                                               geometry::DepthOrder::forward};
	struct Canvas
	{
		unsigned w, h;
		float focal;
		bool ortho;
		ScreenFilter filter;
		geometry::Projective<float, clip, void> lens;
		std::vector<gs_gpu::Splat> rows;
		explicit Canvas(const Controls& c)
			: w(c.width), h(c.height), focal(.99f * h * c.zoom), ortho(c.presses['P'] % 2),
			  filter(c.presses['F'] % 2 ? ScreenFilter::original : ScreenFilter::compensated)
		{
			using namespace geometry;
			float x = w * 2.f / focal, y = h * 2.f / focal;
			lens = ortho ?
			           orthographic<clip, void, float>({-x, x, -y, y, .01f, 100.f}).value() :
			           perspective_intrinsics<clip, void, float>({focal, focal, w * .5f, h * .5f, float(w), float(h),
			                                                      ScreenY::down, PixelCenters::half_integer},
			                                                     .01f, 100.f)
			               .value();
		}
		void add(const S& s)
		{
			auto z = s.geometry.center.coordinates()[2];
			if (z <= .01f || s.alpha < 1.f / 255.f)
				return;
			auto e = ewa(lens, s.geometry, {0, 0, float(w), float(h), geometry::ScreenY::down});
			if (!e || !e->covariance)
				return;
			auto f = filter_screen(*e->covariance, filter, .4f).value();
			auto q = make_conic(f.covariance).value();
			rows.push_back({e->x, e->y, z, f.peak_scale * s.alpha, q.xx, q.xy, q.yy, s.rgb[0], s.rgb[1], s.rgb[2],
			                unsigned(s.id)});
		}
		ParametricRay<float> ray(unsigned x, unsigned y) const
		{
			auto u = (x + .5f - w * .5f) / focal, v = (h * .5f - y - .5f) / focal;
			if (ortho)
				return {P{vec(4 * u, 4 * v, 0)}, Dir{vec(0, 0, 1)}, .01f};
			return {P{}, Dir{vec(u, v, 1)}, .01f};
		}
		Frame cpu(std::string info, unsigned first = 0, unsigned last = ~0u)
		{
			last = std::min(h, last);
			std::stable_sort(rows.begin(), rows.end(),
			                 [](auto& a, auto& b)
			                 {
								 return std::tie(a.depth, a.id) < std::tie(b.depth, b.id);
							 });
			Frame out{w, h, std::vector<Pixel>(size_t(w) * (last - first)), std::move(info)};
			constexpr float limit = 1.f / 255.f;
			for (const auto& p : rows)
			{
				if (p.alpha < limit)
					continue;
				auto det = p.qxx * p.qyy - p.qxy * p.qxy;
				float k = 2 * std::log(p.alpha / limit) / det;
				float dx = std::sqrt(k * p.qyy) + 1, dy = std::sqrt(k * p.qxx) + 1;
				for (int y = std::max(int(first), int(p.y - dy)); y < std::min(int(last), int(p.y + dy) + 1); y++)
					for (int x = std::max(0, int(p.x - dx)); x < std::min(int(w), int(p.x + dx) + 1); x++)
					{
						auto a = weight(Conic<float>{p.qxx, p.qxy, p.qyy}, x + .5f - p.x, y + .5f - p.y, p.alpha);
						if (a < limit)
							continue;
						auto& dest = out.rgba[(y - first) * w + x];
						float f = (1 - dest[3]) * a;
						dest[0] += f * p.r;
						dest[1] += f * p.g;
						dest[2] += f * p.b;
						dest[3] += f;
					}
			}
			return out;
		}
	};
	inline Color highlight(Dir d, unsigned degree)
	{
		const std::array<Color, 9> coefs{{{1.4f, 1.1f, 1.2f},
		                                  {.4f, -.5f, .2f},
		                                  {.1f, .1f, .1f},
		                                  {.2f, .3f, 1.2f},
		                                  {},
		                                  {},
		                                  {-.1f, .2f, .3f},
		                                  {-.9f, -.6f, .2f},
		                                  {.5f, .7f, -.2f}}};
		return evaluate_sh<float, void>(coefs, degree, d, Transfer::saturate).value();
	}
} // namespace demo
