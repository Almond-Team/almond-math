#include <iostream>
#include <thread>

#include "canvas.hpp"
#include "deep.hpp"
#include "session.hpp"
#include "studio.hpp"
#include "tiles.hpp"

namespace demo
{
	constexpr int top = 44, foot = 96;
	auto domain(Window& w) -> Grid
	{
		return {std::clamp(w.width(), 64u, 2048u), unsigned(std::clamp(int(w.height()) - top - foot, 32, 1024))};
	}
	struct Explorer
	{
		Window& window;
		Scheduler run;
		Journal log;
		bool exporting = false;
		std::uint64_t preview_id{}, final_id{};
		double preview_ms{}, complete_ms{};
		float u = .75f, v = .5f;
		bool dirty = true, slider = false;
		std::vector<C> history;
		Sample cursor;
		std::uint64_t cursor_version{};
		float prev_u = -1, prev_v = -1;
		void handle(Event e)
		{
			log.record(window, e);
			if (e.type == Event::key && e.x == 'S')
			{
				exporting = dirty = true;
				return;
			}
			auto p = run.params;
			auto style = run.view;
			const auto width = int(window.width()), height = int(window.height());
			if (!width || height <= top + foot)
				return;
			if (e.type == Event::key)
			{
				switch (e.x)
				{
					case 'F':
						p.family = (p.family + 1) % unsigned(names.size());
						break;
					case 'G':
						p.gpu = !p.gpu;
						break;
					case 'P':
						style.palette = (style.palette + 1) % 4;
						break;
					case 'E':
						style.exposure = exposure(style.exposure);
						break;
					case 37:
						p.angle = std::max(0.f, p.angle - 5);
						p.family = 0;
						break;
					case 39:
						p.angle = std::min(90.f, p.angle + 5);
						p.family = 0;
						break;
					case 38:
						p.limit = std::min(1024u, 2 * p.limit);
						break;
					case 40:
						p.limit = std::max(8u, p.limit / 2);
						break;
					case 'R':
						p = {};
						style = {};
						break;
					default:
						return;
				}
			}
			else if (e.type == Event::scroll)
				p.scale = std::clamp(p.scale * (e.x > 0 ? .8f : 1.25f), .0001f, 8.f);
			else if (e.type == Event::click || e.type == Event::drag || e.type == Event::hover)
			{
				if (e.type == Event::click)
					slider = e.y >= height - foot;
				if (e.type != Event::hover && slider)
				{
					p.angle = 90 * std::clamp(float(e.x - 16) / std::max(1, width - 32), 0.f, 1.f);
					p.family = 0;
				}
				else if (e.y >= top && e.y < height - foot && e.x >= 0 && e.x < width)
				{
					u = (e.x + .5f) / width;
					v = (e.y - top + .5f) / (height - top - foot);
					if (e.type != Event::hover && u < .5f)
					{
						const auto c = Coordinates(p)(u, v).c;
						p.x = c.real;
						p.y = c.imaginary;
					}
				}
				else
					return;
			}
			else if (e.type != Event::resize)
				return;
			run.style(style);
			run.request(p, domain(window));
			dirty = true;
		}
		auto draw() -> bool
		{
			const auto& f = run.current();
			if (f.revision != run.math)
				return false;
			if (f.values.empty() || window.height() <= top + foot || !window.width())
				return false;
			const auto p = run.params;
			Canvas canvas(window);
			const int w = canvas.w, h = canvas.h, bottom = h - foot;
			const auto style = run.view;
			std::vector<Pixel> colors;
			colors.reserve(f.values.size());
			for (auto& sample : f.values)
			{
				const auto t =
					style.palette >= 2 ? std::sqrt(sample.trap) * 1.5f : std::log2(float(sample.steps) + 1) * .34f;
				colors.push_back(
					sample.status == api::Status::budget && style.palette < 2 ? 0xff070e19 :
					sample.status >= api::Status::singular                    ? 0xffef7489 :
															 Canvas::ramp(t, style.exposure, style.palette));
			}
			for (int y = top; y < bottom; ++y)
				for (int x = 0; x < w; ++x)
					canvas.dot(x, y, colors[((y - top) * f.grid.h / (bottom - top)) * f.grid.w + x * f.grid.w / w]);
			canvas.line(w / 2, top, w / 2, bottom, 0xff74899c);
			if (cursor_version != run.math || u != prev_u || v != prev_v)
			{
				history.clear();
				cursor = evaluate(Coordinates(p)(u, v), p.limit, &history);
				prev_u = u;
				prev_v = v;
				cursor_version = run.math;
			}
			const auto pos = [&](C z, bool left)
			{
				return std::pair{int(w * ((left ? .25f : .75f) + (z.real + (left ? .5f : 0.f)) / (7.2f * p.scale))),
				                 int(top + (bottom - top) * (.5f - z.imaginary / (3.6f * p.scale)))};
			};
			const auto [cx, cy] = pos({p.x, p.y}, true);
			if (cx >= 0 && cx < w / 2 && cy >= top && cy < bottom)
				canvas.cross(cx, cy, 0xffffcc65);
			canvas.cross(int(w * u), int(top + (bottom - top) * v), 0xffffffff);
			for (size_t i = 1; i < history.size(); ++i)
			{
				const auto a = history[i - 1], b = history[i];
				auto visible = [&](C z)
				{
					return std::max(std::abs(z.real), std::abs(z.imaginary)) < 1.8f * p.scale;
				};
				if (visible(a) && visible(b))
				{
					auto [x, y] = pos(a, false);
					auto [s, t] = pos(b, false);
					canvas.line(x, y, s, t, 0xffffdb95);
				}
			}
			const int thumb = 16 + int((w - 32) * (p.angle / 90));
			for (int j = 13; j < 16; ++j)
			{
				canvas.line(16, bottom + j, w - 16, bottom + j, 0xff31425b);
				canvas.line(16, bottom + j, thumb, bottom + j, 0xff52debf);
			}
			for (int i = -3; i <= 3; ++i)
				canvas.line(thumb + i, bottom + 8, thumb + i, bottom + 21, 0xffeefffb);
			auto caption =
				std::format("{}   /   {}   /   {} steps   /   {}", names[p.family], p.gpu ? "GPU" : "CPU", p.limit,
				            run.finished ? "complete" : std::format("refining {}%", run.progress()));
			window.annotate(
				canvas.image,
				{{16, 12, std::format("MANDELBROT      c = {:.5f} {:+.5f}i", p.x, p.y), 0xff8ee9dc},
				 {w / 2 + 14, 12, caption, 0xfffcd394},
				 {16, bottom + 26,
				  std::format(
					  "Julibrot  {:.1f} deg      gold = orbit  {}      |dz|  {}      trap  {:.5g}      status  {}",
					  p.angle, cursor.steps,
					  cursor.derivative_status ? "undefined" : std::format("{:.5g}", cursor.derivative), cursor.trap,
					  unsigned(cursor.status))},
				 {16, bottom + 48,
				  "Click left to set c     /     Drag slider or Left, Right     /     Wheel zoom     /     Up, Down "
				  "iterations"},
				 {16, bottom + 69,
				  "F   Formula      G   CPU / GPU      P   Palette / trap      E   Exposure      R   Reset      S   "
				  "Save      Esc   Quit",
				  0xff9cb1c6}});
			if (!window.present(canvas.image))
				return false;
			if (!run.finished && preview_id != run.math)
			{
				preview_id = run.math;
				preview_ms = run.elapsed_ms();
				std::cout << "preview revision=" << run.math << " ms=" << preview_ms
				          << " discarded samples=" << run.dropped_samples << '\n';
			}
			if (run.finished && final_id != run.math)
			{
				final_id = run.math;
				complete_ms = run.elapsed_ms();
				std::cout << "complete revision=" << run.math << " ms=" << complete_ms
				          << " rejected tiles=" << run.dropped << " samples=" << run.work << '\n';
			}
			if (exporting && run.finished)
			{
				save("explorer", canvas,
				     std::format("formula={} c={} {} angle={} scale={} limit={} gpu={} palette={} exposure={} "
				                 "cursor={} {} grid={} {}",
				                 names[p.family], p.x, p.y, p.angle, p.scale, p.limit, p.gpu, style.palette,
				                 style.exposure, u, v, f.grid.w, f.grid.h));
				exporting = false;
			}
			return true;
		}
		double compute_ms{}, show_ms{};
		void check()
		{
			Scheduler fresh;
			fresh.cache.set_budget(0);
			fresh.request(run.params, domain(window));
			while (!fresh.finished)
				fresh.accept(fresh.compute(window));
			if (run.current().revision != run.math || run.current().values != fresh.current().values)
				throw std::runtime_error("Fresh frame mismatch");
		}
		void finish()
		{
			while (!run.finished)
			{
				if (!window.poll())
					throw std::runtime_error("Window closed");
				auto t = Clock::now();
				auto changed = run.accept(run.compute(window));
				compute_ms += elapsed(t);
				if (changed)
				{
					t = Clock::now();
					if (!draw())
						throw std::runtime_error("Presentation failed");
					show_ms += elapsed(t);
				}
			}
		}
	};
	void verify_cache(Window& w)
	{
		for (size_t bytes : {65536uz, 1048576uz})
		{
			Scheduler run;
			run.cache.set_budget(bytes);
			auto frame = [&](float angle, Grid grid)
			{
				Planes p;
				p.angle = angle;
				run.request(p, grid);
				while (!run.finished)
					run.accept(run.compute(w));
			};
			constexpr Grid g{128, 64};
			frame(0, g);
			const auto snapshot = run.current().values;
			frame(42, g);
			const auto before = run.work;
			frame(0, g);
			if (snapshot != run.current().values || (bytes > 65536) != (before == run.work) || run.cache.peak > bytes ||
			    run.peak_frames != (96 * 48 + g.size()) * sizeof(Sample))
				throw std::runtime_error("Tile cache budget");
			Tile query{run.math, true, g, 0, {}};
			if (run.cache.find(run.params, query, true))
				throw std::runtime_error("History from summaries");
			std::cout << "A B A budget=" << bytes << " samples repeated=" << run.work - before
			          << " peak cache=" << run.cache.peak << " frame bytes=" << run.peak_frames << '\n';
			const auto old = run.work;
			frame(0, {256, 128});
			if (run.work - old < 256 * 128)
				throw std::runtime_error("Reused displaced centers");
		}
	}
	void verify_publication(Window& w)
	{
		const Grid grid{128, 64};
		Scheduler run, reference;
		Planes a, b, c;
		b.angle = 20;
		c.angle = 35;
		run.request(a, grid);
		while (!run.finished)
			run.accept(run.compute(w));
		run.request(b, grid);
		const auto delayed = run.compute(w);
		run.request(c, grid);
		while (run.current().revision != run.math)
			run.accept(run.compute(w));
		const auto preview = run.current().values;
		if (run.accept(delayed) || preview != run.current().values)
			throw std::runtime_error("Late B replaced C");
		const auto first = run.compute(w);
		run.accept(first);
		run.accept(first);
		auto computed = run.work;
		run.style({1.5f, 1});
		if (run.work != computed || run.math != 3 || run.display != 1 || run.dropped != 2)
			throw std::runtime_error("Incorrect invalidation");
		while (!run.finished)
			run.accept(run.compute(w));
		reference.request(c, grid);
		while (!reference.finished)
			reference.accept(reference.compute(w));
		if (run.current().values != reference.current().values ||
		    run.work - computed != grid.size() - first.values.size())
			throw std::runtime_error("C differs from clean evaluation");
		std::cout << "A B C validated, dropped=" << run.dropped << " final samples=" << grid.size() << '\n';
	}
	void verify(Window& w)
	{
		unsigned compared = 0;
		for (unsigned m = 0; m < names.size(); ++m)
		{
			Planes p;
			p.family = m;
			p.x = -.25f;
			p.y = .125f;
			for (float angle : {0.f, 45.f, 90.f})
			{
				p.angle = angle;
				Coordinates plane(p);
				std::array args{plane(.25f, .5f), plane(.75f, .5f, 1), plane(.8f, .55f, 2)};
				const auto result = device_samples(w, args, 3);
				for (unsigned i = 0; i < args.size(); ++i)
				{
					auto a = evaluate(args[i], 3), b = result[i];
					const auto near = [](float x, float y)
					{
						return std::abs(x - y) <= 2e-4f * std::max(1.f, std::abs(x));
					};
					if (a.steps != b.steps || a.status != b.status || !near(a.trap, b.trap) ||
					    a.derivative_status != b.derivative_status ||
					    (!a.derivative_status && !near(a.derivative, b.derivative)))
						throw std::runtime_error(
							std::format("Probe {} / {} / {} steps {} {} trap {} {} derivative {} {}", m, angle, i,
							            a.steps, b.steps, a.trap, b.trap, a.derivative, b.derivative));
					++compared;
				}
				if (!m && (angle == 0 || angle == 90))
				{
					auto map = angle == 0 ? maps::PowerMap::mandelbrot : maps::PowerMap::julia;
					const auto& q = args[2];
					auto ref = maps::power_orbit(map, angle == 0 ? complex(q.c) : complex(q.z), 3, complex(q.c));
					if (ref.orbit.index != result[2].steps)
						throw std::runtime_error("Julibrot endpoint");
				}
			}
		}
		std::cout << "checked probes=" << compared << '\n';
	}
} // namespace demo
auto main(int argc, char** argv) -> int
try
{
	using namespace demo;
	Window window;
	window.title("Almond Math   /   Orbit explorer");
	std::string mode = argc > 1 ? argv[1] : "";
	if (mode == "--zoom" || mode == "--verify-zoom")
		return deep::explore(window, mode == "--verify-zoom", argc, argv);
	if (mode == "--window-test")
	{
		window.exercise();
		return 0;
	}
	Explorer app{window};
	if (mode == "--record" && argc == 3)
		app.log.open(argv[2]);
	app.run.request({}, domain(window));
	if (mode == "--timings" || mode == "--replay" || mode == "--burst")
	{
		if (argc != 3)
			throw std::runtime_error("Specify an event file");
		if (mode == "--replay")
		{
			Journal::replay(window, argv[2],
			                [&](Event e)
			                {
								app.handle(e);
								app.finish();
							});
			app.finish();
			app.check();
			app.exporting = true;
			return app.draw() ? 0 : 2;
		}
		window.resize(800, 540);
		app.log.open(argv[2]);
		app.handle({Event::key, 'G'});
		app.finish();
		std::array<double, 21> first{}, complete{};
		double cost = 0;
		size_t discarded = 0;
		for (unsigned i = 0; i < first.size(); ++i)
		{
			std::optional<Tile> late;
			if (mode == "--burst")
			{
				app.handle({Event::click, 25 + int(i) * 38, 460});
				auto start = Clock::now();
				late = app.run.compute(window);
				cost += elapsed(start);
				discarded += late->values.size();
			}
			app.handle({Event::click, 16 + int(i) * 38, 460});
			app.compute_ms = app.show_ms = 0;
			if (late)
			{
				auto t = Clock::now();
				require(app.run.accept(app.run.compute(window)), "GPU preview");
				app.compute_ms = elapsed(t);
				t = Clock::now();
				require(app.draw(), "preview display");
				app.show_ms = elapsed(t);
				require(!app.run.accept(*late), "stale tile");
			}
			app.finish();
			std::cout << "frame " << i << " " << app.preview_ms << " " << app.complete_ms << " " << app.compute_ms
			          << " " << app.show_ms << '\n';
			first[i] = app.preview_ms;
			complete[i] = app.complete_ms;
		}
		app.check();
		std::cout << "stale=" << app.run.dropped << " discarded=" << discarded << " cost_ms=" << cost << '\n';
		std::ranges::sort(first);
		std::ranges::sort(complete);
		std::cout << "preview p50=" << first[10] << " p95=" << first[19] << " complete p50=" << complete[10]
		          << " p95=" << complete[19] << '\n';
		app.exporting = true;
		return app.draw() ? 0 : 2;
	}
	if (mode == "--verify")
	{
		verify(window);
		verify_publication(window);
		verify_cache(window);
		app.finish();
		app.handle({Event::key, 'G'});
		app.handle({Event::click, 192, 246});
		app.finish();
		app.handle({Event::click, 16, int(window.height()) - 81});
		app.finish();
		app.handle({Event::drag, int(window.width() / 2), int(window.height()) - 81});
		app.finish();
		app.handle({Event::drag, int(window.width()) - 16, int(window.height()) - 81});
		app.finish();
		const auto count = app.run.work;
		app.handle({Event::key, 'P'});
		app.handle({Event::key, 'E'});
		if (!app.draw() || count != app.run.work || app.history.empty())
			return 2;
		std::cout << "input and palette OK  samples=" << count << '\n';
		return 0;
	}
	while (window.poll())
	{
		while (auto e = window.event())
			app.handle(*e);
		if (!window.width() || window.height() <= top + foot)
		{
			std::this_thread::sleep_for(std::chrono::milliseconds(25));
			continue;
		}
		if (!app.run.finished)
			app.dirty |= app.run.accept(app.run.compute(window));
		else if (!app.dirty)
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		if (app.dirty && app.run.current().revision == app.run.math && !app.run.current().values.empty())
			app.dirty = !app.draw();
	}
	return 0;
}
catch (const std::exception& e)
{
	std::cerr << e.what() << '\n';
	return 1;
}
