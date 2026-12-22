#include "canvas.hpp"
namespace demo
{
	Frame draw(const Controls& c)
	{
		Canvas canvas(c);
		float size = 1 + .22f * (c.presses['S'] % 4), tilt = .48f * std::sin(c.angle + c.time + .65f);
		float shear = .32f * (c.presses['D'] % 4);
		auto l = (2 + c.presses['L']) % 3;
		for (unsigned i = 0; i < 120; i++)
		{
			float a = i * 2.39996323f, r = .115f * std::sqrt(float(i));
			auto p = vec(1.47f + r * std::cos(a), r * std::sin(a), 4 + .4f * std::cos(3 * a + c.angle));
			auto s = object(i, p, scale(vec(.13f, .073f, .09f), size), .76f,
			                highlight(Dir{vec(std::cos(a + c.angle), std::sin(a), 1)}, l));
			auto j = linalg::identity<VectorSpace<3>, float>();
			j(0, 1) = shear + .8f * std::sin(a + c.angle);
			s.geometry = deform(s.geometry, P{p + vec(shear * p[1], 0, 0)}, j).value();
			canvas.add(s);
		}
		canvas.add(object(121, vec(1.5f, 0, 4), vec(.29f, .45f, .13f), .86f, {1.f, .23f, .04f}));
		auto frame = canvas.cpu("CPU | 2D disk / 3D cloud | S size D shear P projection F filter L SH Z depth");
		Surfel<float> disk{P{vec(-1.45f, 0, 4)}, D{vec(.52f * size, .08f, tilt)},
		                   D{vec(shear * .3f, .6f * size, .06f)}};
		float depth = 0;
		for (unsigned y = 0; y < c.height; y++)
			for (unsigned x = 0; x < c.width / 2; x++)
			{
				auto sample = intersect_surfel(disk, canvas.ray(x, y));
				if (!sample || !sample->depth)
					continue;
				if (x == c.width / 4 && y == c.height / 2)
					depth = *sample->depth;
				auto a = sample->weight;
				float s = .5f + .5f * std::cos(7 * sample->u) * std::cos(7 * sample->v);
				Color rgb = c.presses['Z'] % 2 ? Color{*sample->depth * .15f, .2f, 1.f - *sample->depth * .12f} :
				                                 Color{.04f + .5f * s, .65f, .85f - .35f * s};
				frame.rgba[y * c.width + x] = {a * rgb[0], a * rgb[1], a * rgb[2], a};
			}
		if (c.check)
		{
			Surfel<float> d{P{vec(0, 0, 2)}, D{vec(1, 0, 1)}, D{vec(0, 1, 0)}};
			auto p = intersect_surfel(d, ParametricRay<float>{P{}, Dir{vec(1, 0, 3)}}).value();
			require(p.depth && std::abs(*p.depth - 3) < 1e-5f && std::abs(p.weight - std::exp(-.5f)) < 1e-5f,
			        "disk depth");
			Controls q{};
			q.width = q.height = 101;
			Canvas test(q);
			test.filter = ScreenFilter::original;
			test.add(object(0, vec(0, 0, 2), vec(.2f, .4f, .3f), .7f, {1, 0, 0}));
			require(std::abs(test.cpu("").rgba[5100][0] - .7f) < 1e-6f, "center alpha");
		}
		frame.info += " z=" + std::to_string(depth);
		return frame;
	}
} // namespace demo
