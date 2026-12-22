#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <vector>

#include "window.hpp"

namespace demo
{
	struct Canvas
	{
		int w, h;
		std::vector<Pixel> image;
		explicit Canvas(Window& win) : w(int(win.width())), h(int(win.height())), image(size_t(w) * h, 0xff0d1523) {}
		void dot(int x, int y, Pixel c)
		{
			if (unsigned(x) < unsigned(w) && unsigned(y) < unsigned(h))
				image[y * w + x] = c;
		}
		void line(int x, int y, int u, int v, Pixel c)
		{
			int n = std::max({std::abs(x - u), std::abs(y - v), 1});
			for (int i = 0; i <= n; ++i)
				dot(x + (u - x) * i / n, y + (v - y) * i / n, c);
		}
		void cross(int x, int y, Pixel c)
		{
			line(x - 5, y, x + 5, y, c);
			line(x, y - 5, x, y + 5, c);
		}
		static auto ramp(float t, float exposure, unsigned palette) -> Pixel
		{
			if (!std::isfinite(t))
				return 0xfffc638a;
			constexpr std::array<Pixel, 6> sea{0x101833, 0x293d81, 0x168fa8, 0x81edcf, 0xffd49d, 0x101833};
			constexpr std::array<Pixel, 6> sun{0x281735, 0x812554, 0xe55742, 0xffb255, 0xfff1cc, 0x281735};
			auto& colors = palette % 2 ? sun : sea;
			t = (t - std::floor(t)) * 5;
			unsigned i = std::min(unsigned(t), 4u);
			Pixel result = 0xff000000;
			for (unsigned k : {0u, 8u, 16u})
			{
				const auto a = float((colors[i] >> k) & 255), b = float((colors[i + 1] >> k) & 255);
				result |= unsigned(std::clamp(exposure * std::lerp(a, b, t - i), 0.f, 255.f)) << k;
			}
			return result;
		}
	};
} // namespace demo
