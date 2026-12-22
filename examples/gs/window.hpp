#pragma once
#include <array>
#include <string>
#include <vector>

namespace demo
{
	struct Frame
	{
		unsigned width, height;
		std::vector<std::array<float, 4>> rgba;
		std::string info;
	};
	struct Controls
	{
		unsigned width = 640, height = 360;
		float angle{}, time{}, zoom = 1;
		std::array<unsigned, 256> presses{};
		std::string file;
		bool check{};
	};
	Frame draw(const Controls&);
} // namespace demo
