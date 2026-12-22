#pragma once

#include <chrono>
#include <thread>

#include "almond/math/fractals/parameters.hpp"
#include "session.hpp"

namespace demo
{
	using Clock = std::chrono::steady_clock;
	enum class Edit
	{
		ignore,
		style,
		math,
		extend
	};
	inline auto elapsed(Clock::time_point t) -> double
	{
		return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
	}
	inline void require(bool test, const char* why)
	{
		if (!test)
			throw std::runtime_error(why);
	}
	inline auto exposure(float x) -> float
	{
		static const almond::math::fractals::Parameter<float> gain{"exposure",
		                                                           1,
		                                                           .25f,
		                                                           3,
		                                                           .5f,
		                                                           2,
		                                                           almond::math::fractals::Impact::style,
		                                                           almond::math::fractals::Interpolation::logarithmic};
		auto status = gain.edit(x, x >= 2 ? .5f : x * 1.25f);
		require(status.has_value(), "exposure");
		return x;
	}
	// This resampling is for presentation only. Every fine sample is still evaluated.
	template <class T>
	void preview_background(std::vector<T>& values, unsigned coarse, unsigned fine)
	{
		require(values.size() == size_t(coarse) * coarse && fine > coarse, "invalid preview extent");
		auto preview = std::move(values);
		values.resize(size_t(fine) * fine);
		for (unsigned i = 0; i < fine; ++i)
			for (unsigned j = 0; j < fine; ++j)
				values[i * fine + j] = preview[(i * coarse / fine) * coarse + j * coarse / fine];
	}
	struct Version
	{
		std::uint64_t revision = 1, block = 0;
		auto operator==(const Version&) const -> bool = default;
	};
	template <class Scene>
	struct Studio
	{
		Window& w;
		Scene scene;
		Journal journal;
		Version next;
		bool reset = true, finished = false, dirty = true, exporting = false;
		std::uint64_t style = 0, stale = 0, discarded = 0;
		double cost = 0, compute = 0, present = 0, preview = 0, complete = 0;
		Clock::time_point start = Clock::now();
		Clock::time_point last_shown{};
		void event(Event e)
		{
			journal.record(w, e);
			auto t = Clock::now();
			if (e.type == Event::key && e.x == 113)
			{
				exporting = dirty = true;
				return;
			}
			auto edit = e.type == Event::resize ? Edit::style : scene.edit(e);
			if (edit == Edit::ignore)
				return;
			dirty = true;
			if (edit == Edit::style)
			{
				++style;
				return;
			}
			start = t;
			if (!finished && next.block)
			{
				discarded += next.block;
				cost += compute;
			}
			reset = edit == Edit::math || reset;
			finished = false;
			next = {next.revision + 1, 0};
			compute = present = preview = complete = 0;
		}
		auto accept(Version v, bool last) -> bool
		{
			if (finished || v != next)
			{
				++stale;
				return false;
			}
			++next.block;
			finished = last;
			dirty = finished || dirty || !preview || elapsed(last_shown) >= 12;
			return true;
		}
		void tick()
		{
			if (!finished)
			{
				auto v = next;
				auto t = Clock::now();
				if (reset)
				{
					scene.begin(w);
					reset = false;
				}
				auto done = scene.step(w);
				compute += elapsed(t);
				require(accept(v, done), "unexpected generation");
			}
			if (!dirty)
				return;
			auto t = Clock::now();
			Canvas c(w);
			scene.draw(w, c);
			w.annotate(c.image, {{16, c.h - 25,
			                      std::format("F2 export    F3 exposure    {}    {}    block {}    {}", Scene::name,
			                                  next.revision, next.block, finished ? "complete" : "refining"),
			                      0xff92aece}});
			if (exporting && finished)
			{
				save(Scene::name, c, scene.parameters());
				exporting = false;
			}
			dirty = !w.present(c.image);
			present += elapsed(t);
			if (!dirty)
			{
				last_shown = Clock::now();
				if (!preview)
					preview = elapsed(start);
				if (finished && !complete)
					complete = elapsed(start);
			}
		}
		void finish()
		{
			unsigned guard = 0;
			do
			{
				require(++guard < 10000, "no progress");
				tick();
			}
			while (!finished || dirty);
		}
		void verify()
		{
			finish();
			scene.check(w);
			auto previous = next;
			event(scene.change(0));
			tick();
			auto delayed = next;
			event(scene.change(1));
			tick();
			require(next.revision > previous.revision + 1 && !accept(delayed, true), "late result");
			auto current = next;
			event({Event::key, 114});
			require(next == current && !accept({next.revision, 0}, false), "style or duplicate");
			if constexpr (requires { scene.preview_samples(); })
			{
				auto small = scene.n;
				auto old = scene.preview_samples();
				tick();
				const auto& now = scene.preview_samples();
				auto large = scene.n;
				require(large > small && scene.row < large, "missing refinement");
				for (unsigned y = scene.row; y < large; ++y)
					for (unsigned x = 0; x < large; ++x)
						require(now[y * large + x] == old[(y * small / large) * small + x * small / large],
						        "cleared preview");
				std::cout << "retained preview samples=" << large * (large - scene.row) << '\n';
			}
			finish();
			scene.check(w);
			std::cout << "stale=" << stale << " discarded=" << discarded << " cost_ms=" << cost << '\n';
		}
		void timings(const char* log)
		{
			journal.open(log);
			finish();
			std::array<double, 21> first{}, last{};
			for (unsigned i = 0; i < 21; ++i)
			{
				event(scene.change(2 * i));
				tick();
				auto late = next;
				event(scene.change(2 * i + 1));
				tick();
				require(!accept(late, true), "late publication");
				finish();
				first[i] = preview;
				last[i] = complete;
				std::cout << "frame " << i << " " << preview << " " << complete << " " << compute << " " << present
				          << '\n';
			}
			scene.check(w);
			std::ranges::sort(first);
			std::ranges::sort(last);
			std::cout << "preview p50=" << first[10] << " p95=" << first[19] << " complete p50=" << last[10]
			          << " p95=" << last[19] << " stale=" << stale << " discarded=" << discarded << " cost_ms=" << cost
			          << '\n';
		}
	};
	template <class Scene>
	auto client(int argc, char** argv) -> int
	try
	{
		Window window;
		window.title(std::string("Almond Math  /  ") + Scene::name);
		Studio<Scene> app{window};
		std::string mode = argc > 1 ? argv[1] : "";
		if (mode == "--verify")
		{
			app.verify();
			app.scene.exercise(window);
			return 0;
		}
		if (mode == "--timings" || mode == "--replay")
		{
			require(argc == 3, "event file required");
			window.resize(800, 540);
			if (mode == "--timings")
				app.timings(argv[2]);
			else
			{
				app.finish();
				Journal::replay(window, argv[2],
				                [&](Event e)
				                {
									auto revision = app.next.revision;
									app.event(e);
									if (revision != app.next.revision)
										app.tick();
									if (e.type == Event::key && e.x == 114)
										app.finish();
								});
				app.finish();
				app.scene.check(window);
			}
			app.exporting = app.dirty = true;
			app.finish();
			return 0;
		}
		if (mode == "--record" && argc == 3)
			app.journal.open(argv[2]);
		while (window.poll())
		{
			while (auto e = window.event())
				app.event(*e);
			if (!window.width() || !window.height() || (app.finished && !app.dirty))
				std::this_thread::sleep_for(std::chrono::milliseconds(8));
			else
				app.tick();
		}
		return 0;
	}
	catch (const std::exception& e)
	{
		std::cerr << e.what() << '\n';
		return 1;
	}
} // namespace demo
