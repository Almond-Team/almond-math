#include "almond/math/fractals/composition.hpp"
#include "almond/math/graph.hpp"
#include "expression.hpp"
#include "planes.hpp"
#include "studio.hpp"

namespace demo::formula
{
	namespace g = math::graph;
	using Trail = std::vector<State>;
	struct Ports
	{
		g::Port<Program> expression, ready;
		g::Port<Arguments> args;
		g::Port<State> start;
		g::Port<Trail> history;
	};
	auto build(g::Recorder& r) -> Ports
	{
		auto p = r.input<Program>("expression");
		auto a = r.input<Arguments>("c, a, b");
		auto x = r.input<State>("z, prev");
		auto ready = r.apply<Program>(
			"prepared recurrence",
			[](Program p)
			{
				return p;
			},
			p);
		auto h = r.apply<Trail>(
			"orbit history",
			[](const Program& prog, Arguments args, State initial)
			{
				Trail out{initial};
				for (int i = 0; i < 64; ++i)
				{
					auto next = prog.step(out.back(), args);
					if (!next)
						break;
					out.push_back(*next);
					if (std::hypot(next->z.real, next->z.imaginary) > 2)
						break;
				}
				return out;
			},
			ready, a, x);
		return {p, ready, a, x, h};
	}
	struct Playground
	{
		static constexpr auto name = "formula_playground";
		Editor editor;
		std::string draft = editor.source, message = "Type a formula, then Enter. F4 clears the line.";
		State initial{{.12, .05}, {-.1, .1}};
		Arguments args;
		unsigned selected = 0, row = 0, n = 0;
		float gain = 1;
		bool compare = true;
		Trail trail;
		std::vector<unsigned> field;
		using Recorded = typename decltype(g::record(build))::value_type;
		Recorded graph = g::record(build).value();
		g::Execution run{graph.plan};
		size_t bound{};
		Playground()
		{
			run.set_budget(1 << 18);
		}
		static auto change(unsigned) -> Event
		{
			return {Event::key, 39};
		}
		auto params()
		{
			return std::array<double*, 8>{
				&args.c.real,           &args.c.imaginary,           &initial.z.real, &initial.z.imaginary,
				&initial.previous.real, &initial.previous.imaginary, &args.a,         &args.b};
		}
		auto edit(Event e) -> Edit
		{
			if (e.type == Event::character)
			{
				if (e.x == 8)
				{
					if (!draft.empty())
						draft.pop_back();
				}
				else if (e.x >= 32 && e.x < 127)
				{
					if (draft.size() < 257)
						draft += char(e.x);
					else
						message = "text limit 256";
				}
				else
					return Edit::ignore;
				return Edit::style;
			}
			if (e.type == Event::click)
			{
				initial.z = {double(e.x - 16) / 120 - 1.6, 1.6 - double(e.y - 110) / 120};
				return Edit::math;
			}
			if (e.type != Event::key)
				return Edit::ignore;
			switch (e.x)
			{
				case 13:
					{
						auto a = editor.replace(draft);
						if (!a)
						{
							message = std::format("column {}   {}", a.error().at + 1, a.error().reason);
							return Edit::style;
						}
						message = "Applied";
						return Edit::math;
					}
				case 115:
					draft.clear();
					return Edit::style;
				case 114:
					gain = exposure(gain);
					return Edit::style;
				case 116:
					compare = !compare;
					return Edit::math;
				case 9:
					selected = (selected + 1) % 8;
					return Edit::style;
				case 37:
				case 39:
					{
						auto& x = *params()[selected];
						auto change = e.x == 39 ? .005 : -.005;
						static const maps::Parameter<double> value{"coefficient",        0, -64, 64, -2, 2,
						                                           maps::Impact::samples};
						if (!value.edit(x, x + change))
							return Edit::ignore;
						return Edit::math;
					}
				default:
					return Edit::ignore;
			}
		}
		std::string comparison;
		void begin(Window& w)
		{
			auto& h = graph.ports;
			if (bound != editor.revision)
			{
				run.set(h.expression, editor.program).value();
				bound = editor.revision;
			}
			run.set(h.args, args).value();
			run.set(h.start, initial).value();
			trail = run.evaluate(h.history).value();
			auto last = editor.program.step(trail.back(), args);
			if (!last)
				message = std::format("column {}   {}", last.error().at + 1, last.error().reason);
			comparison = "CPU only";
			auto [kind, weight] = editor.program.shader(args);
			auto xy = [](Complex c)
			{
				return api::Pair{float(c.real), float(c.imaginary)};
			};
			auto in = api::bind_formula(kind, 23, xy(initial.z), xy(args.c), xy(initial.previous), {weight, 0});
			if (compare && in)
			{
				auto gpu = device_samples(w, std::span(&*in, 1), 64).front();
				comparison = std::format("CPU {} / GPU {} steps", trail.size() - 1, gpu.steps);
			}
			else if (compare)
				comparison = "GPU unavailable for this expression";
			row = n = 0;
		}
		auto sample(unsigned x, unsigned y, unsigned size, unsigned limit) const -> unsigned
		{
			State s = initial;
			s.z = {3.2 * ((x + .5) / size - .5), 3.2 * (.5 - (y + .5) / size)};
			for (unsigned i = 0; i < limit; ++i)
			{
				if (std::hypot(s.z.real, s.z.imaginary) > 2)
					return i + 1;
				auto r = editor.program.step(s, args);
				if (!r)
					return 255;
				s = *r;
			}
			return 0;
		}
		auto step(Window&) -> bool
		{
			if (!n || row == n)
			{
				n = n ? 192 : 48;
				row = 0;
				if (n == 48)
					field.resize(n * n);
				else
					preview_background(field, 48, n);
			}
			unsigned end = std::min(n, row + (n == 48 ? 48 : 12));
			for (; row < end; ++row)
				for (unsigned x = 0; x < n; ++x)
					field[row * n + x] = sample(x, row, n, n == 48 ? 12 : 48);
			return n == 192 && row == n;
		}
		auto parameters() const -> std::string
		{
			return std::format("{}\nz={},{}  prev={},{}  c={},{} a={} b={} gain={} compare={}", editor.source,
			                   initial.z.real, initial.z.imaginary, initial.previous.real, initial.previous.imaginary,
			                   args.c.real, args.c.imaginary, args.a, args.b, gain, compare);
		}
		void draw(Window& w, Canvas& c)
		{
			for (unsigned y = 0; y < 384; ++y)
				for (unsigned x = 0; x < 384; ++x)
				{
					unsigned k = field[y * n / 384 * n + x * n / 384];
					c.dot(16 + x, 110 + y,
					      k == 0   ? 0xff152338 :
					      k == 255 ? 0xffff4876 :
					                 Canvas::ramp(.16f * std::log2(float(k) + 1), gain, 0));
				}
			for (size_t i = 0; i < trail.size(); ++i)
			{
				auto to = [](double x)
				{
					return int(std::clamp(x, -8., 8.) * 120);
				};
				auto p = trail[i].z;
				auto prev = trail[i ? i - 1 : 0].z;
				if (std::max({std::abs(p.real), std::abs(p.imaginary), std::abs(prev.real),
				              std::abs(prev.imaginary)}) <= 1.6)
					c.line(208 + to(prev.real), 302 - to(prev.imaginary), 208 + to(p.real), 302 - to(p.imaginary),
					       0xfff7ce8c);
			}
			constexpr std::array names{"c.real", "c.imag", "z.real", "z.imag", "prev.real", "prev.imag", "a", "b"};
			auto& h = graph.ports;
			auto stats = run.statistics();
			std::string ops;
			for (size_t i = 0; i < editor.program.count; ++i)
				ops += editor.program.ops[i].code;
			std::string values;
			for (size_t j = 0; j < std::min<size_t>(2, trail.size()); ++j)
				values += std::format("  {}:{:.2f}{:+.2f}i", j, trail[j].z.real, trail[j].z.imaginary);
			w.annotate(c.image,
			           {{16, 12, "ORBIT LAB    /    " + editor.source, 0xff75e5cf},
			            {16, 42, "> " + draft + "_", 0xffffffff},
			            {16, 73, message, 0xffffce8c},
			            {424, 111, "Tab selects    arrows edit    F5 CPU / GPU"},
			            {424, 143, std::format("{} = {:.4f}", names[selected], *params()[selected]), 0xff75e5cf},
			            {424, 178,
			             std::format("c = {:.4f} {:+.4f}i    a = {:.3f}    b = {:.3f}", args.c.real, args.c.imaginary,
			                         args.a, args.b)},
			            {424, 205,
			             std::format("z = {:.3f} {:+.3f}i    prev = {:.3f} {:+.3f}i", initial.z.real,
			                         initial.z.imaginary, initial.previous.real, initial.previous.imaginary)},
			            {424, 247, "GRAPH    expression -> prepare -> orbit", 0xff75e5cf},
			            {424, 276,
			             std::format("prepare {}    history {}    hits {}    {} bytes", run.evaluations(h.ready.node),
			                         run.evaluations(h.history.node), stats.hits, stats.bytes)},
			            {424, 305, "Postfix    " + ops},
			            {424, 345, comparison, 0xffffce8c},
			            {424, 382, "HISTORY   " + values},
			            {424, 416, std::format("Gold line = orbit     Rows {} / {}", row, n), 0xfff7ce8c},
			            {424, 453, "sin   cos   exp   conj   pi   i   +   -   *   /   ^   ( )"}});
		}
		const auto& preview_samples() const
		{
			return field;
		}
		void check(Window&)
		{
			require(field.size() == 192 * 192, "resolution");
			for (unsigned j = 0; j < field.size(); ++j)
				require(field[j] == sample(j % n, j / n, n, 48), "stale field");
			if (editor.revision == 1)
				require(run.evaluations(graph.ports.ready.node) == 1, "recompiled expression");
		}
		void exercise(Window& w)
		{
			auto enter = [&](std::string s)
			{
				edit({Event::key, 115});
				for (char c : s)
					edit({Event::character, c});
				auto effect = edit({Event::key, 13});
				if (effect == Edit::math)
					begin(w);
				return effect;
			};
			require(enter("z^2+c+0.35*prev") == Edit::math, "Phoenix input");
			auto expected = trail;
			auto revision = editor.revision;
			require(enter("z^2+(c") == Edit::style && editor.revision == revision && expected == trail, "invalid edit");
			require(enter("z^2+c+a*prev") == Edit::math && expected == trail, "named parameter");
			using namespace math::fractals;
			auto plan = compose_steps<State, Arguments>(
							{{CompositionMode::leaf}},
							[](size_t, State s, Arguments p, auto)
							{
								return State{s.z * s.z + p.c + s.previous * p.a, s.z};
							},
							1)
			                .value();
			std::array<State, 2048> reference{};
			for (unsigned mode = 0; mode < 3; ++mode)
			{
				auto t = Clock::now();
				double checksum = 0;
				for (int j = 0; j < 2048; ++j)
				{
					auto s = initial;
					s.z.real += .00001 * j;
					for (int i = 0; i < 8; ++i)
					{
						if (!mode)
							s = complex_step(s, Formula<double>{ComplexMap::phoenix, args.c, {args.a, 0}}).value();
						else if (mode == 1)
							s = plan.apply(s, args, i).value();
						else
							s = editor.program.step(s, args).value();
						if (!j && size_t(i + 1) < trail.size())
							require(s == trail[i + 1], "trajectory mismatch");
					}
					if (!mode)
						reference[j] = s;
					else
						require(s == reference[j], "result mismatch");
					checksum += s.z.real;
				}
				std::cout << "mode=" << mode << " us=" << elapsed(t) * 1000 << " sum=" << checksum << '\n';
			}
			require(enter("z^2+c") == Edit::math && comparison.starts_with("CPU ") && comparison.contains(" / GPU "),
			        "GPU formula");
		}
	};
} // namespace demo::formula
auto main(int argc, char** argv) -> int
{
	return demo::client<demo::formula::Playground>(argc, argv);
}
