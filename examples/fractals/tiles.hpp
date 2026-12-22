#pragma once

#include <algorithm>
#include <chrono>
#include <list>
#include <stdexcept>

#include "planes.hpp"

namespace demo
{
	using Clock = std::chrono::steady_clock;
	struct Grid
	{
		unsigned w, h;
		friend bool operator==(const Grid&, const Grid&) = default;
		auto size() const -> size_t
		{
			return size_t(w) * h;
		}
	};
	struct Tile
	{
		std::uint64_t revision;
		bool full;
		Grid grid;
		unsigned begin;
		std::vector<Sample> values;
	};
	struct Frame
	{
		std::uint64_t revision{};
		Grid grid{};
		std::vector<Sample> values;
	};
	struct View
	{
		float exposure = 1;
		unsigned palette = 0;
		friend bool operator==(const View&, const View&) = default;
	};
	class TileCache
	{
		struct Entry
		{
			Planes params;
			Tile tile;
			auto cost() const -> size_t
			{
				return sizeof(Entry) + 2 * sizeof(void*) + tile.values.capacity() * sizeof(Sample);
			}
		};
		std::list<Entry> recent;
		size_t used{}, budget = 32u << 20;
		void trim(size_t reserve)
		{
			while (!recent.empty() && used > budget - reserve)
			{
				used -= recent.back().cost();
				recent.pop_back();
			}
		}

	public:
		size_t hits{}, peak{};
		void set_budget(size_t bytes)
		{
			budget = bytes;
			trim(0);
		}
		auto bytes() const -> size_t
		{
			return used;
		}
		// Exact grids only. Summary channels cannot retrospectively supply an orbit trace.
		auto find(Planes p, Tile& output, bool need_history = false) -> bool
		{
			if (need_history)
				return false;
			for (auto i = recent.begin(); i != recent.end(); ++i)
			{
				auto& t = i->tile;
				if (p == i->params && output.grid == t.grid && output.full == t.full && output.begin == t.begin)
				{
					output.values = t.values;
					recent.splice(recent.begin(), recent, i);
					++hits;
					return true;
				}
			}
			return false;
		}
		void remember(Planes p, const Tile& t)
		{
			if (!recent.empty() && recent.front().params == p && recent.front().tile.grid == t.grid &&
			    recent.front().tile.full == t.full && recent.front().tile.begin == t.begin)
				return;
			const size_t cost = sizeof(Entry) + 2 * sizeof(void*) + t.values.size() * sizeof(Sample);
			if (cost > budget)
				return;
			trim(cost);
			recent.push_front({p, t});
			used += recent.front().cost();
			trim(0);
			peak = std::max(used, peak);
		}
	};
	class Scheduler
	{
		unsigned cursor{};
		Frame visible, pending;
		Grid full{};
		bool refining = false;
		Clock::time_point start;
		void prepare(Grid grid)
		{
			pending.grid = grid;
			pending.revision = math;
			if (pending.values.capacity() < grid.size())
				std::vector<Sample>{}.swap(pending.values);
			pending.values.resize(grid.size());
			peak_frames =
				std::max(peak_frames, sizeof(Sample) * (visible.values.capacity() + pending.values.capacity()));
			cursor = 0;
		}

	public:
		Planes params;
		View view;
		TileCache cache;
		size_t peak_frames{};
		std::uint64_t math{}, display{}, work{}, dropped{};
		double first_ms{}, final_ms{};
		bool finished = true;
		std::uint64_t dropped_samples{};
		auto elapsed_ms() const -> double
		{
			return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
		}
		auto current() const -> const Frame&
		{
			return visible;
		}
		auto progress() const -> unsigned
		{
			return finished ? 100 : unsigned(100 * size_t(cursor) / pending.grid.size());
		}
		void style(View style)
		{
			if (view != style)
			{
				view = style;
				++display;
			}
		}
		void request(Planes p, Grid grid)
		{
			if (math && params == p && grid == full)
				return;
			if (!grid.w || !grid.h || grid.size() > UINT32_MAX)
				throw std::runtime_error("Invalid grid");
			if (!finished)
				dropped_samples += cursor;
			++math;
			params = p;
			full = grid;
			start = Clock::now();
			finished = refining = false;
			first_ms = final_ms = 0;
			prepare({std::min(grid.w, 96u), std::min(grid.h, 48u)});
		}
		// A single outstanding tile bounds input latency. The next tile is issued on demand.
		auto compute(Window& window) -> Tile
		{
			if (finished)
				throw std::runtime_error("No pending frame");
			const auto g = pending.grid;
			const auto count = std::min(unsigned(g.size()) - cursor, params.gpu ? 16384u : 1024u);
			const auto limit = refining ? params.limit : std::min(24u, params.limit);
			Tile tile{math, refining, g, cursor, {}};
			if (cache.find(params, tile))
				return tile;
			const Coordinates plane(params);
			std::vector<api::Input> args;
			args.reserve(count);
			for (unsigned k = cursor; k < cursor + count; ++k)
				args.push_back(plane((float(k % g.w) + .5f) / g.w, (float(k / g.w) + .5f) / g.h, k));
			if (params.gpu)
				tile.values = device_samples(window, args, limit);
			else
			{
				tile.values.reserve(count);
				for (const auto& p : args)
					tile.values.push_back(evaluate(p, limit));
			}
			work += count;
			return tile;
		}
		auto accept(const Tile& tile) -> bool
		{
			if (finished || tile.revision != math || tile.full != refining || tile.grid != pending.grid ||
			    tile.begin != cursor || tile.values.empty() || tile.values.size() > pending.values.size() - cursor)
			{
				++dropped;
				return false;
			}
			cache.remember(params, tile);
			std::ranges::copy(tile.values, pending.values.begin() + cursor);
			cursor += unsigned(tile.values.size());
			if (cursor != pending.values.size())
				return false;
			std::swap(visible, pending);
			const auto elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
			if (!refining)
			{
				first_ms = elapsed;
				refining = true;
				prepare(full);
			}
			else
			{
				finished = true;
				final_ms = elapsed;
			}
			return true;
		}
	};
} // namespace demo
