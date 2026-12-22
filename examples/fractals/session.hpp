#pragma once

#include <fstream>
#include <iomanip>
#include <iostream>

#include "canvas.hpp"

namespace demo
{
	inline void save(const std::string& base, const Canvas& image, const std::string& parameters)
	{
		std::ofstream ppm(base + ".ppm", std::ios::binary), text(base + ".txt");
		ppm << "P6\n" << image.w << ' ' << image.h << "\n255\n";
		for (auto c : image.image)
			for (unsigned s : {16u, 8u, 0u})
				ppm.put(char((c >> s) & 255));
		text << parameters << '\n';
		if (!ppm.flush() || !text.flush())
			throw std::runtime_error("Cannot export " + base);
		std::cout << "saved " << base << ".ppm\n";
	}

	struct Journal
	{
		std::ofstream out;
		void open(const std::string& path)
		{
			out.open(path);
			if (!out)
				throw std::runtime_error("Cannot open event log");
			out << "almond-input-v1\n";
		}
		void record(const Window& w, Event e)
		{
			if (!out.is_open() || !w.width() || !w.height())
				return;
			out << w.width() << ' ' << w.height() << ' ' << int(e.type) << ' ' << e.x << ' ' << e.y << '\n';
			if (!out.flush())
				throw std::runtime_error("Cannot record input");
		}
		template <class Callback>
		static void replay(Window& window, const std::string& path, Callback callback)
		{
			std::ifstream in(path);
			std::string tag;
			if (!(in >> tag) || tag != "almond-input-v1")
				throw std::runtime_error("Unknown recording");
			unsigned w, h;
			int type, x, y;
			while (in >> std::ws && !in.eof())
			{
				if (!(in >> w >> h >> type >> x >> y) || !w || !h || w > 8192 || h > 8192 || type < 0 ||
				    type > Event::character || x < -65536 || x > 65536 || y < -65536 || y > 65536)
					throw std::runtime_error("Invalid event");
				if (window.width() != w || window.height() != h)
					window.resize(w, h);
				callback(Event{Event::Type(type), x, y});
			}
		}
	};
} // namespace demo
