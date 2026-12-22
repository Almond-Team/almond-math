#pragma once

#include <chrono>
#include <cstdlib>
#include <thread>

#include "almond/math/gpu/fractal_zoom.hpp"
#include "almond/math/interop/zoom_refine.hpp"
#include "session.hpp"

namespace demo::deep
{
	namespace z = almond::math::fractals::zoom;
	namespace gpu = almond::math::gpu::fractals;
	using F = z::Scalar<160>;
	using Complex = z::Pair<160>;
	using Seed = z::Seed<160>;
	using View = z::View<160>;
	using Clock = std::chrono::steady_clock;
	struct PixelResult
	{
		unsigned step;
		bool escaped;
	};
	struct Frame
	{
		View v;
		unsigned limit, across, w, h, row = 0, retries = 0;
		size_t bytes{};
		std::vector<PixelResult> pixels;
		std::vector<gpu::Pair> anchors;
		struct Anchor
		{
			Complex center;
			unsigned base, length;
		};
		std::vector<Anchor> regions;
		auto position(F x, F y) const -> Complex
		{
			return v.center + Complex{(x - .5) * v.scale, (.5 - y) * v.scale * h / w};
		}
		Frame(View view, unsigned n, unsigned grid, unsigned width, unsigned height)
			: v(view), limit(n), across(grid), w(width), h(height), pixels(w * h)
		{
			if (position(0, 0) == position(F(1) / w, 0) || position(0, 0) == position(0, F(1) / h))
				throw std::runtime_error("pixel step below 160-bit resolution");
			std::optional<z::Reference<160>> central;
			for (unsigned j = 0; j < grid; ++j)
				for (unsigned i = 0; i < grid; ++i)
				{
					auto c = position((F(i) + .5) / grid, (F(j) + .5) / grid);
					auto ref = z::direct(Seed{{}, c}, limit, 1 << 20).value();
					if (grid > 1 && ref.escaped)
					{
						if (!central)
							central = z::direct(Seed{{}, view.center}, limit, 1 << 20).value();
						if (central->history.size() > ref.history.size())
						{
							c = view.center;
							auto same = std::ranges::find(regions, c, &Anchor::center);
							if (same != regions.end())
							{
								auto saved = *same;
								regions.push_back(saved);
								continue;
							}
							ref = *central;
						}
					}
					regions.push_back({c, unsigned(anchors.size()), unsigned(ref.history.size())});
					for (const auto& a : ref.history)
					{
						auto pair = z::narrow<float>(a);
						if (!pair)
						{
							regions.back().length = 1;
							break;
						}
						anchors.push_back({pair->real, pair->imaginary});
					}
				}
		}
		auto point(unsigned id) const -> Complex
		{
			return position((F(id % w) + .5) / w, (F(id / w) + .5) / h);
		}
		auto direct(unsigned id) const -> PixelResult
		{
			auto r = z::direct(Seed{{}, point(id)}, limit, 1 << 20).value();
			return {unsigned(r.history.size() - 1), r.escaped};
		}
		void advance(Window& window, unsigned rows)
		{
			const unsigned offset = row * w;
			auto begin = offset, end = std::min(h, row + rows) * w;
			if (end == begin)
				return;
			std::vector<gpu::ZoomInput> input;
			std::vector<bool> retry;
			for (auto id = begin; id < end; ++id)
			{
				const auto& r = regions[(id / w * across / h) * across + (id % w) * across / w];
				auto d = z::narrow<float>(point(id) - r.center);
				retry.push_back(!d);
				gpu::Pair dc{};
				if (d)
					dc = {d->real, d->imaginary};
				input.push_back({id, r.base, r.length, limit, {}, dc});
			}
			auto p = gpu::prepare_zoom(input, anchors).value();
			auto path = std::getenv("ALMOND_SHADERS");
			if (!path)
				throw std::runtime_error("Set ALMOND_SHADERS");
			std::vector<gpu::ZoomOutput> output(input.size());
			bytes = std::max(bytes, p.words.size() * 4 + output.size() * sizeof(gpu::ZoomOutput));
			window.compute(std::filesystem::path(path) / "fractal_zoom.spv", std::as_bytes(std::span(p.words)),
			               std::as_writable_bytes(std::span(output)), p.groups, unsigned(input.size()));
			for (auto& r : output)
			{
				if (r.id != begin || r.decision > 2)
					throw std::runtime_error("invalid zoom ID");
				if (retry[begin - offset] || r.decision == 2)
				{
					++retries;
					pixels[r.id] = direct(r.id);
				}
				else
					pixels[r.id] = {r.index, r.decision == 1};
				++begin;
			}
			row = end / w;
		}
	};
	inline auto fixed(const F& x)
	{
		return x.str(112, std::ios_base::fixed);
	}
	inline auto explore(Window& window, bool verify, int argc, char** argv) -> int
	{
		View view = View::parse("-0.743643887037151", "0.131825904205330", "0.000002").value();
		if (argc == 5)
			view = View::parse(argv[2], argv[3], argv[4]).value();
		window.title("Almond Math  /  Deep zoom  /  160 bits");
		unsigned grid = 1, limit = 128, palette = 0;
		if (verify)
		{
			for (unsigned k : {1u, 2u})
			{
				for (unsigned j = 0; j < 4; ++j)
				{
					auto t = Clock::now();
					Frame f(view, limit, k, 65, 33);
					f.advance(window, f.h);
					auto ms = std::chrono::duration<double, std::milli>(Clock::now() - t).count();
					unsigned errors = 0;
					for (unsigned i = 0; i < f.pixels.size(); ++i)
					{
						auto p = f.direct(i);
						errors += p.step != f.pixels[i].step || p.escaped != f.pixels[i].escaped;
					}
					std::cout << "anchors=" << k * k << " ms=" << ms << " bytes=" << f.bytes << " retries=" << f.retries
					          << " errors=" << errors << '\n';
					if (errors)
						return 2;
				}
			}
			return 0;
		}
		std::optional<Frame> frame;
		std::vector<PixelResult> preview;
		bool dirty = true, exporting = false;
		while (window.poll())
		{
			while (auto e = window.event())
			{
				auto key = e->type == Event::key ? e->x : 0;
				if (key == 'S' || key == 'P')
				{
					if (key == 'P')
						++palette;
					else
						exporting = true;
					dirty = true;
					continue;
				}
				if (key == 'A')
					grid = grid == 1 ? 2 : 1;
				else if (key == 38)
					limit = std::min(2048u, limit * 2);
				else if (key == 40)
					limit = std::max(16u, limit / 2);
				else if (e->type == Event::scroll)
				{
					auto next = view.scale * (e->x > 0 ? .5 : 2.);
					if (next < ldexp(F(1), -136) || next > 8)
						continue;
					view.scale = next;
				}
				else if (e->type == Event::click && frame && window.width() && window.height())
					view.center = frame->position(F(e->x) / window.width(), F(e->y) / window.height());
				else
					continue;
				frame.reset();
				preview.clear();
				dirty = true;
			}
			if (!window.width() || !window.height())
			{
				std::this_thread::sleep_for(std::chrono::milliseconds(15));
				continue;
			}
			if (!frame)
				frame.emplace(view, limit, grid, 48, 30);
			auto& f = *frame;
			if (f.row < f.h)
			{
				f.advance(window, f.w == 48 ? 30 : 4);
				dirty = true;
			}
			if (!dirty)
			{
				std::this_thread::sleep_for(std::chrono::milliseconds(10));
				continue;
			}
			Canvas c(window);
			for (int y = 0; y < c.h; ++y)
				for (int x = 0; x < c.w; ++x)
				{
					unsigned j = y * f.h / c.h;
					auto p =
						j < f.row ? f.pixels[j * f.w + x * f.w / c.w] : preview[(y * 30 / c.h) * 48 + x * 48 / c.w];
					c.dot(x, y, p.escaped ? Canvas::ramp(p.step * .035f, 1, palette) : 0xff111a2bu);
				}
			window.annotate(c.image, {{16, 12,
			                           std::format("DEEP 160    wheel zoom    click center    A anchors {}    arrows "
			                                       "{} steps    P palette    S save",
			                                       grid * grid, limit)},
			                          {16, 34,
			                           std::format("{} / {} rows    {} direct retries    width {}", f.row, f.h,
			                                       f.retries, view.scale.str(8, std::ios_base::scientific))}});
			dirty = !window.present(c.image);
			if (f.row == f.h && f.w == 48)
			{
				preview = f.pixels;
				frame.emplace(view, limit, grid, 240, 150);
			}
			else if (f.row == f.h && exporting)
			{
				save("explorer-zoom", c,
				     "x=" + fixed(view.center.real) + "\ny=" + fixed(view.center.imaginary) +
				         "\nwidth=" + fixed(view.scale) + "\nbits=160\nanchors=" + std::to_string(grid * grid) +
				         "\nlimit=" + std::to_string(limit) + "\npalette=" + std::to_string(palette));
				exporting = false;
			}
		}
		return 0;
	}
} // namespace demo::deep
