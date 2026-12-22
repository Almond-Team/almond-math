#include "almond/math/fractals/accumulation.hpp"
#include "almond/math/fractals/chain.hpp"
#include "studio.hpp"

namespace demo
{
	using namespace almond::math;
	namespace fl = fractals::flame;
	struct Flames
	{
		static constexpr auto name = "flame_studio";
		using M = fl::Map<double, 2>;
		using A = fractals::Accumulation<2, 3>;
		static constexpr unsigned N = 256;
		static constexpr A::Knots knots{0, .5, 1};
		static constexpr std::array kinds{fl::Kind::swirl, fl::Kind::sinusoidal, fl::Kind::julia, fl::Kind::linear,
		                                  fl::Kind::heart};
		static constexpr std::array labels{"swirl", "sinusoidal", "Julia", "linear", "heart"};
		struct Params
		{
			double x, y, r, scale, p, amount, color;
			unsigned kind;
		};
		std::array<Params, 3> settings{{{-.42, -.33, .23, .62, 1, .28, .05, 0},
		                                {.43, -.26, -.32, .56, 1, .38, .55, 1},
		                                {0, .52, .19, .59, 1, .19, .95, 2}}};
		std::array<double, 9> transitions{.8, 1, 1, 1, .85, 1, 1, 1, .8};
		unsigned selected = 0, column = 1, palette = 0;
		float gain = 1;
		double mix = 0;
		bool final = false;
		std::uint64_t series = 0, limit = 65536;
		std::optional<fractals::MapSelection> selection;
		std::array<M, 3> maps;
		M finish;
		fl::Chain<double, 2> chain;
		std::optional<A> density;
		auto parameters() const -> std::string
		{
			auto text = std::format("key=19,27 chain=11 limit={} t={} final={} palette={} gain={}", limit, mix, final,
			                        palette, gain);
			for (auto p : settings)
				text +=
					std::format("\n{} {} {} {} {} {} {} {}", p.x, p.y, p.r, p.scale, p.p, p.amount, p.color, p.kind);
			text += "\ntransitions";
			for (auto t : transitions)
				text += std::format(" {}", t);
			return text;
		}
		static auto change(unsigned) -> Event
		{
			return {Event::key, 39};
		}
		auto edit(Event e) -> Edit
		{
			if (e.type != Event::key)
				return Edit::ignore;
			auto& p = settings[selected];
			switch (e.x)
			{
				case 114:
					gain = exposure(gain);
					return Edit::style;
				case 'P':
					palette ^= 1;
					return Edit::style;
				case 9:
					selected = (selected + 1) % 3;
					return Edit::style;
				case 'J':
					column = (column + 1) % 3;
					return Edit::style;
				case 37:
				case 39:
					p.r += e.x == 39 ? .045 : -.045;
					break;
				case 38:
				case 40:
					p.scale = std::clamp(p.scale + (e.x == 38 ? .025 : -.025), .2, .9);
					break;
				case 'X':
					p.x = p.x > .75 ? -.8 : p.x + .05;
					break;
				case 'Y':
					p.y = p.y > .75 ? -.8 : p.y + .05;
					break;
				case 'D':
					p.p = p.p > 2 ? .1 : p.p + .1;
					break;
				case 'V':
					p.kind = (p.kind + 1) % kinds.size();
					break;
				case 'W':
					p.amount = p.amount > .94 ? 0 : p.amount + .05;
					break;
				case 'C':
					p.color = p.color > .94 ? 0 : p.color + .05;
					break;
				case 'F':
					final = !final;
					break;
				case 'T':
					mix = mix > .95 ? 0 : std::min(1., mix + .1);
					break;
				case 'M':
					{
						auto& x = transitions[3 * selected + column];
						x = x > 1.9 ? .1 : x + .2;
						break;
					}
				case 32:
					if (limit <= UINT32_MAX - 65536)
					{
						limit += 65536;
						return Edit::extend;
					}
					return Edit::ignore;
				default:
					return Edit::ignore;
			}
			limit = 65536;
			return Edit::math;
		}
		void begin(Window&)
		{
			++series;
			chain = {};
			chain.id = 11;
			std::array<double, 3> p{};
			static const fractals::Parameter<double> positive{
				"scale", .6, .1, .95, .3, .85, fractals::Impact::series, fractals::Interpolation::logarithmic};
			for (unsigned i = 0; i < 3; ++i)
			{
				auto v = settings[i];
				p[i] = v.p;
				double a = v.r + mix * (i - 1.) * .85, s = positive.mix(v.scale, .52, mix).value();
				auto& map = maps[i];
				auto& l = map.before.linear;
				l(0, 0) = l(1, 1) = std::cos(a) * s;
				l(0, 1) = -std::sin(a) * s;
				l(1, 0) = -l(0, 1);
				map.before.translation = geometry::Displacement<double, void, 2>{linalg::make_vec(v.x, v.y)};
				double weight = std::lerp(v.amount, .15, mix);
				map.variations = {{fl::Kind::linear, 1 - weight}, {kinds[v.kind], weight}};
				map.color = v.color;
			}
			finish.variations = {{fl::Kind::linear, .66}, {fl::Kind::swirl, .34}};
			finish.speed = 0;
			selection = fractals::MapSelection::make(fractals::MapWeights::make(p, transitions).value()).value();
			statistics::AxisBins axis;
			for (unsigned j = 0; j <= N; ++j)
				axis.edges.push_back(2.6 * (double(j) / N - .5));
			density = A::make(series, knots, {axis, axis}).value();
		}
		void advance(std::uint64_t count)
		{
			fl::Series<double, 2> path{*selection, maps, {19, 27}, 12, final ? &finish : nullptr};
			auto block = density->block(chain.id, chain.next, chain.next + count);
			path.advance(chain, count,
			             [&](auto, auto, auto, const auto& obs)
			             {
							 auto& x = obs.position.coordinates();
							 block.observe({x[0], x[1]}, obs.color, obs.opacity).value();
						 })
				.value();
			require(density->deliver(block).value(), "duplicate density");
		}
		auto step(Window&) -> bool
		{
			if (limit > chain.next)
				advance(std::min<std::uint64_t>(chain.next ? 8192 : 4096, limit - chain.next));
			return chain.next == limit;
		}
		void draw(Window& w, Canvas& c)
		{
			auto& v = settings[selected];
			int size = std::max(32, std::min(c.w - 315, c.h - 116));
			std::array<Pixel, N * N> pixels{};
			A::Colors ramp{linalg::make_vec(.28, .4, 1.), linalg::make_vec(.05, 1., .72),
			               linalg::make_vec(1., .38, .08)};
			if (palette)
				std::swap(ramp[0], ramp[2]);
			auto bins = density->grid().cells();
			for (size_t i = 0; i < bins.size(); ++i)
			{
				auto& b = bins[i];
				Pixel p = 0xff0d1523;
				if (b.weight)
				{
					p = 0xff000000;
					auto rgb = density->color_sum(i, knots, ramp).value();
					for (unsigned ch = 0; ch < 3; ++ch)
					{
						auto value = std::sqrt(rgb[ch] / b.weight) *
						             std::log1p(b.weight * 65536. / double(chain.next)) * .36 * gain;
						p |= unsigned(std::clamp(value, 0., 1.) * 255) << (8 * (2 - ch));
					}
				}
				pixels[i] = p;
			}
			for (int x = 0; x < size; ++x)
				for (int y = 0; y < size; ++y)
					c.dot(16 + x, 66 + y, pixels[(x * N / size) * N + (N - 1 - y * N / size)]);
			auto total = density->grid().totals();
			int sidebar = 40 + size;
			w.annotate(
				c.image,
				{{16, 12, "FLAME STUDIO    /    Tab map    J destination    M transition    Space extend    P palette",
				  0xff8bf8d3},
				 {16, 38,
				  std::format("Series {}    {} / {} steps    {} accepted    {} outside", series, chain.next, limit,
				              total.count[0], total.count[1])},
				 {sidebar, 74, std::format("MAP {}    ->    {}", selected + 1, column + 1), 0xffffc877},
				 {sidebar, 110, std::format("X / Y   position     {:.2f}   {:.2f}", v.x, v.y)},
				 {sidebar, 138, std::format("Arrows   turn {:.2f}   scale {:.2f}", v.r, v.scale)},
				 {sidebar, 178,
				  std::format("D   weight {:.2f}    M   link {:.2f}", v.p, transitions[selected * 3 + column])},
				 {sidebar, 215, std::format("V   {}    W   mix {:.2f}", labels[v.kind], v.amount)},
				 {sidebar, 250, std::format("C   color {:.2f}", v.color)},
				 {sidebar, 282, std::format("F   final swirl {}", final ? "on" : "off")},
				 {sidebar, 320, std::format("T   interpolate {:.1f}", mix)},
				 {sidebar, 370, "TRANSITIONS", 0xff8bf8d3},
				 {sidebar, 400,
				  std::format("{:.2f}     {:.2f}     {:.2f}", transitions[0], transitions[1], transitions[2])},
				 {sidebar, 422,
				  std::format("{:.2f}     {:.2f}     {:.2f}", transitions[3], transitions[4], transitions[5])},
				 {sidebar, 444,
				  std::format("{:.2f}     {:.2f}     {:.2f}", transitions[6], transitions[7], transitions[8])}});
		}
		void check(Window& w)
		{
			auto fresh = *this;
			fresh.begin(w);
			fresh.advance(limit);
			auto a = density->grid().cells(), b = fresh.density->grid().cells();
			require(chain.next == limit && density->grid().totals().count[0] > 0, "empty chain");
			for (size_t j = 0; j < a.size(); ++j)
			{
				require(a[j].count == b[j].count, "density mismatch");
				for (unsigned k = 0; k < 3; ++k)
					require(std::abs(a[j].sums[k] - b[j].sums[k]) < 1e-8, "weight mismatch");
			}
		}
		void exercise(Window& w)
		{
			auto id = series, count = chain.next;
			auto key = [&](int c)
			{
				return edit({Event::key, c});
			};
			require(key('P') == Edit::style && id == series && count == chain.next, "palette replay");
			require(key(32) == Edit::extend, "continue");
			while (!step(w))
			{}
			check(w);
			for (auto k : std::string("MDVWXYCFT"))
				require(key(k) == Edit::math, "map edit");
			begin(w);
			require(chain.next == 0 && series == id + 1 && density->grid().totals().inside == 0, "density reset");
			while (!step(w))
			{}
			check(w);
			Canvas c(w);
			draw(w, c);
			w.present(c.image);
			std::cout << "checks palette continuation transition affine variation color final interpolation OK\n";
		}
	};
} // namespace demo
auto main(int argc, char** argv) -> int
{
	return demo::client<demo::Flames>(argc, argv);
}
