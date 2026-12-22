#include "canvas.hpp"
namespace demo
{
	namespace
	{
		auto observe(float angle, bool coupled, bool opacity)
		{
			using Model = Gaussian6D<float>;
			Model::Blocks b{};
			b.mean_x = vec(0, 0, 4);
			b.mean_u[2] = 1;
			b.xx = linalg::diagonal(vec(.075f, .035f, .035f));
			b.uu = scale(linalg::identity<Model::U, float>(), .39f);
			if (coupled)
				b.xu(0, 0) = .15f;
			auto model = Model::from_blocks(b, .82f).value();
			auto d =
				perspective_condition(P{vec(-4 * std::sin(angle), 0, 4 - 4 * std::cos(angle))}, model.anchor()).value();
			return model.evaluate(d, OpacityPolicy<float>{opacity ? OpacityProfile::exact : OpacityProfile::constant})
			    .value();
		}
	} // namespace
	Frame draw(const Controls& c)
	{
		if (c.check)
		{
			auto f = observe(0, true, true), g = observe(.8f, true, true), h = observe(.8f, false, true);
			require(g.mean[0] > .2f && h.mean[0] == 0 && g.alpha < f.alpha && h.alpha == g.alpha &&
			            observe(.8f, true, false).alpha == f.alpha,
			        "directional opacity");
			require(highlight(Dir{vec(0, 0, 1)}, 2) != highlight(Dir{vec(1, 0, 0)}, 2), "directional SH");
		}
		float a = c.angle + c.time + .38f;
		auto res = observe(a, c.presses['C'] % 2 == 0, c.presses['A'] % 2 == 0);
		auto color = highlight(Dir{vec(std::sin(a), 0, std::cos(a))}, c.presses['L'] % 2 ? 0 : 2);
		Canvas canvas(c);
		for (unsigned i = 0; i < 2; ++i)
		{
			float x = i ? 1.47f : -1.47f;
			for (unsigned j = 0; j < 52; j++)
			{
				float phase = j * .12083049f;
				auto s =
					object(i * 100 + j, vec(x + std::cos(phase), std::sin(phase), 4.4f + .35f * std::cos(phase + a)),
					       vec(.2f, .055f, .08f), .61f, {.19f, .44f, .83f});
				s.geometry = transform_about(s.geometry,
				                             linalg::Givens<VectorSpace<3>, float>::make(0, 1, phase + 1.57f)->matrix(),
				                             s.geometry.center)
				                 .value();
				canvas.add(s);
			}
			canvas.add(object(300 + i, vec(x, 0, 4.3f), vec(.57f, .55f, .13f), .66f, {.09f, .29f, .59f}));
			auto s = object(400 + i, vec(x, 0, 4), vec(.275f, .187f, .187f), .82f, color);
			if (i)
			{
				s.geometry = conditional_geometry(res);
				s.geometry.center = s.geometry.center + D{vec(x, 0, 0)};
				s.alpha = res.alpha;
			}
			canvas.add(s);
		}
		return canvas.cpu("CPU | 3DGS vs 6DGS | C coupling A opacity L SH | x=" + std::to_string(res.mean[0]) +
		                  " alpha=" + std::to_string(res.alpha));
	}
} // namespace demo
