#include "almond/math/fractals/algebraic.hpp"
#include "almond/math/fractals/cells.hpp"
#include "almond/math/fractals/spatial.hpp"
#include "almond/math/geometry/point_projection.hpp"
#include "studio.hpp"

namespace demo
{
	using namespace almond::math;
	struct Dimensions
	{
		static constexpr auto name = "multidimensional";
		static constexpr std::array names{"Quaternion Julia", "Bicomplex", "Tricomplex", "Octonion",
		                                  "Mandelbulb",       "Mandelbox", "Hypercube",  "Simplex"};
		static constexpr std::array dims{4u, 4u, 8u, 8u, 3u, 3u, 5u, 5u};
		using V = linalg::Vec<float, 8>;
		using G = linalg::Givens<VectorSpace<8>, float>;
		using Screen = linalg::Vec2<float>;
		unsigned object = 0, axis = 0, n = 0, row = 0, generations = 0, stored = 99;
		float alpha = .25f, beta = .38f, offset = 0, width = 0, gain = 1;
		bool perspective = true;
		std::vector<float> slice;
		std::vector<V> cloud;
		std::vector<geometry::EdgeIndices> edges;
		std::vector<std::array<float, 3>> projected;
		size_t probes = 0;
		double field_ms{}, cloud_ms{};
		auto dim() const
		{
			return dims[object];
		}
		auto idx(unsigned k) const
		{
			return (axis + k) % dim();
		}
		static auto change(unsigned) -> Event
		{
			return {Event::key, 39};
		}
		auto edit(Event e) -> Edit
		{
			if (e.type != Event::key)
				return Edit::ignore;
			switch (e.x)
			{
				case 114:
					gain = exposure(gain);
					return Edit::style;
				case 'F':
					object = (object + 1) % names.size();
					axis = 0;
					break;
				case 'A':
					axis = (axis + 1) % dim();
					break;
				case 'P':
					perspective = !perspective;
					project();
					return Edit::style;
				case 37:
				case 39:
					alpha += e.x == 39 ? .08f : -.08f;
					break;
				case 38:
				case 40:
					beta += e.x == 38 ? .08f : -.08f;
					break;
				case 'W':
					width = width >= .3f ? 0 : width + .05f;
					break;
				case 'S':
					offset = offset >= 1 ? -1 : offset + .05f;
					break;
				default:
					return Edit::ignore;
			}
			return Edit::math;
		}
		auto rotate(V x, bool inverse) const -> V
		{
			auto a = G::make(idx(0), idx(2), alpha).value(), b = G::make(idx(1), idx(dim() >= 4 ? 3 : 2), beta).value();
			return inverse ? a.inverse().apply(b.inverse().apply(x)) : b.apply(a.apply(x));
		}
		auto field(const V& x) const -> float
		{
			using namespace fractals;
			using Q = linalg::Quat<float>;
			using O = numbers::Octonion<float>;
			using B = numbers::Multicomplex<float, 2>;
			using T = numbers::Multicomplex<float, 3>;
			auto orbit = [](auto value, auto constant)
			{
				auto r = algebraic_orbit(AlgebraicMap<decltype(value)>{constant}, value, 16);
				return r.stop == dynamics::Stop::escaped ? float(r.index) / 17.f : 1.f;
			};
			Q q{x[0], x[1], x[2], x[3]}, c{-.4f, .55f, .15f, -.2f};
			B b{{x[0], x[1]}, {x[2], x[3]}}, bc{{-.45f, .46f}, {.08f, .1f}};
			switch (object)
			{
				case 0:
					return orbit(q, c);
				case 1:
					return orbit(b, bc);
				case 2:
					return orbit(T{b, {{x[4], x[5]}, {x[6], x[7]}}}, T{bc, {{.01f, .03f}, {.02f, .01f}}});
				case 3:
					return orbit(O{q, {x[4], x[5], x[6], x[7]}}, O{c, {.12f, 0, .03f, .05f}});
				case 4:
				case 5:
					{
						SpatialMap<float> f{object == 4 ? Family3::mandelbulb : Family3::mandelbox};
						auto r = f.probe(linalg::make_vec(x[0], x[1], x[2]), 16);
						return r ? float(r->steps) / 16.f : 0;
					}
				case 6:
					{
						float d = 0;
						for (unsigned i = 0; i < dim(); ++i)
							d = std::max(d, std::abs(x[i]));
						return std::clamp(1.05f - d, 0.f, 1.f);
					}
				default:
					{
						float d = 0;
						for (unsigned i = 0; i < dim(); ++i)
						{
							auto u = x[i] * .5f + .15f;
							if (u < 0)
								return 0;
							d += u;
						}
						return d <= 1 ? 1.25f - d : 0.f;
					}
			}
		}
		void make_cloud()
		{
			if (object == stored)
				return;
			cloud.clear();
			edges.clear();
			stored = object;
			++generations;
			if (object >= 6)
			{
				unsigned size = object == 6 ? 32 : 6;
				for (unsigned i = 0; i < size; ++i)
				{
					V v{};
					for (unsigned k = 0; k < 5; ++k)
						v[k] = object == 6 ? ((i >> k) & 1 ? .68f : -.68f) : (i == k + 1 ? 1.7f : -.3f);
					cloud.push_back(v);
					for (unsigned j = 0; j < i; ++j)
						if (object == 7 || std::has_single_bit(i ^ j))
							edges.push_back({i, j});
				}
				return;
			}
			for (unsigned id = 0; id < 4096; ++id)
			{
				V p{};
				for (unsigned k = 0; k < 3; ++k)
					p[k] = (float((id >> (k * 4)) & 15) - 7.5f) / 6;
				if (field(p) > .48f)
					cloud.push_back(p);
			}
		}
		void project()
		{
			auto start = Clock::now();
			projected.clear();
			geometry::PointProjection<float, 3, 2> camera{
				{0, 1}, perspective ? geometry::Chart::perspective : geometry::Chart::orthographic, 2, 4};
			for (auto p : cloud)
			{
				auto v = rotate(p, false);
				float x = v[idx(0)], y = v[idx(1)], z = v[idx(2)];
				auto screen = camera(geometry::Point<float, void, 3>{linalg::make_vec(
										 .8f * x + .6f * z, .9f * y - .24f * x + .32f * z, 4.f + .6f * x - .8f * z)})
				                  .value();
				projected.push_back({screen.coordinates()[0], screen.coordinates()[1], z});
			}
			cloud_ms = elapsed(start);
		}
		void begin(Window&)
		{
			make_cloud();
			project();
			probes = 0;
			n = row = 0;
			field_ms = 0;
		}
		auto pixel(unsigned x, unsigned y, unsigned size) const -> float
		{
			float total = 0;
			int samples = width > 0 ? 3 : 1;
			for (int j = 0; j < samples; ++j)
			{
				V p{};
				p[idx(0)] = 3 * ((x + .5f) / size - .5f);
				p[idx(1)] = 3 * (.5f - (y + .5f) / size);
				p[idx(2)] = offset + (j - 1) * width;
				total += field(rotate(p, true));
			}
			return total / samples;
		}
		auto step(Window&) -> bool
		{
			auto t = Clock::now();
			if (!n || row == n)
			{
				n = n ? 112 : 32;
				row = 0;
				if (n == 32)
					slice.resize(n * n);
				else
					preview_background(slice, 32, n);
			}
			unsigned end = std::min(n, row + (n == 32 ? 32 : 14));
			for (; row < end; ++row)
				for (unsigned j = 0; j < n; ++j)
				{
					slice[row * n + j] = pixel(j, row, n);
					probes += width > 0 ? 3 : 1;
				}
			field_ms += elapsed(t);
			return n == 112 && row == n;
		}
		auto parameters() const
		{
			return std::format("{} axes={} angles={},{} offset={} width={} perspective={} exposure={}", names[object],
			                   axis, alpha, beta, offset, width, perspective, gain);
		}
		void draw(Window& w, Canvas& c)
		{
			int size = std::max(16, std::min(c.w / 2 - 36, c.h - 158)), top = 95;
			for (int y = 0; y < size; ++y)
				for (int x = 0; x < size; ++x)
				{
					float a = slice[(y * n / size) * n + x * n / size];
					c.dot(16 + x, top + y, a > 0 ? Canvas::ramp(.03f + .75f * a, gain, 0) : 0xff111d32);
				}
			auto xy = [&](size_t i)
			{
				return std::pair{3 * c.w / 4 + int(size * .26f * projected[i][0]),
				                 top + size / 2 - int(size * .26f * projected[i][1])};
			};
			for (auto [a, b] : edges)
			{
				auto [x, y] = xy(a);
				auto [u, v] = xy(b);
				c.line(x, y, u, v, 0xff427da1);
			}
			for (size_t i = 0; i < projected.size(); ++i)
			{
				auto [x, y] = xy(i);
				float z = projected[i][2];
				auto color = Canvas::ramp(.48f + .18f * z, gain, std::abs(z - offset) < width + .09f ? 1 : 0);
				for (int j = -1; j <= 1; ++j)
					for (int k = -1; k <= 1; ++k)
						c.dot(x + j, y + k, color);
			}
			w.annotate(
				c.image,
				{{16, 14,
				  std::format("SECTIONS   /   {}   {}D      F object    A axes    arrows rotate    S offset    W width "
				              "   P projection",
				              names[object], dim()),
				  0xff7ae4cc},
				 {16, 42,
				  std::format("axes {} {} {}    angles {:.2f} / {:.2f}    offset {:.2f}    layer +/-{:.2f}", idx(0),
				              idx(1), idx(2), alpha, beta, offset, width)},
				 {16, 70, std::format("2D   /   field     {} probes", probes)},
				 {c.w / 2 + 12, 70,
				  std::format("3D   /   {}   {} points", perspective ? "perspective" : "parallel", cloud.size())}});
		}
		const auto& preview_samples() const
		{
			return slice;
		}
		void check(Window&)
		{
			require(n == 112 && row == 112 && !cloud.empty() && projected.size() == cloud.size(), "missing object");
			for (unsigned i = 0; i < n * n; ++i)
				require(slice[i] == pixel(i % n, i / n, n), "section mismatch");
		}
		void exercise(Window& w)
		{
			for (object = 0; object < names.size(); ++object)
			{
				axis = 0;
				width = 0;
				begin(w);
				auto old = generations;
				for (unsigned key : {65u, 38u, 39u, 83u, 87u, 80u})
					edit({Event::key, int(key)});
				begin(w);
				while (!step(w))
				{}
				check(w);
				require(generations == old && probes == 3 * (112 * 112 + 32 * 32), "cloud reuse");
				V test{};
				test[0] = 1;
				require(linalg::length(rotate(rotate(test, true), false) - test) < 1e-5, "rotation");
				Canvas c(w);
				draw(w, c);
				w.present(c.image);
				std::cout << names[object] << " points=" << cloud.size() << " project_ms=" << cloud_ms
				          << " field_ms=" << field_ms << '\n';
			}
		}
	};
} // namespace demo
auto main(int argc, char** argv) -> int
{
	return demo::client<demo::Dimensions>(argc, argv);
}
