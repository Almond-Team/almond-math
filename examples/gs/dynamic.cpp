#include "canvas.hpp"
namespace demo
{
	namespace
	{
		using Joint = Gaussian7D<float>;
		Joint::Blocks parameters(const Controls& c)
		{
			Joint::Blocks b{};
			b.mean_x = vec(2.f, 0, 4);
			b.mean_u[3] = 1;
			b.xx = linalg::diagonal(vec(.085f, .115f, .04f));
			b.uu = linalg::identity<Joint::U, float>();
			b.xu(1, 0) = c.presses['T'] % 2 ? 0 : .235f;
			b.xu(0, 1) = c.presses['D'] % 2 ? 0 : .2f;
			b.uu(0, 1) = b.uu(1, 0) = c.presses['B'] % 2 ? 0 : .42f;
			return b;
		}
		struct Sample
		{
			S linear, rigid, joint;
			V velocity;
		};
		float eye_x(const Controls& c, float seconds)
		{
			return .64f * std::sin(c.angle + (c.presses['K'] % 2 ? seconds : 0));
		}
		Sample sample(const Controls& c, float seconds, std::optional<float> camera_time = {})
		{
			float t = std::sin(seconds);
			auto b = parameters(c);
			if (c.presses['I'] % 2)
			{
				auto candidate = b;
				candidate.uu(0, 1) = candidate.uu(1, 0) = 1.2f;
				if (Joint::from_blocks(candidate))
					b = candidate;
			}
			if (c.presses['R'] % 2)
			{
				Refinement<Joint::Joint, float> r;
				r.lower_delta[0] = .41f * temporal_encoding(t)->at(0);
				b = refine(b, r).value();
			}
			auto model = Joint::from_blocks(b, .95f, 3).value();
			auto stage = model.at_time(t).value();
			auto anchor = stage.anchor();
			P eye{vec(eye_x(c, camera_time.value_or(seconds)), 0, 0)};
			auto view = c.presses['P'] % 2 ? orthographic_condition(Dir{vec(0, 0, 1)}).value() :
			                                 perspective_condition(eye, anchor).value();
			OpacityPolicy<float> profile{c.presses['A'] % 2 ? OpacityProfile::separate : OpacityProfile::exact};
			auto path = c.presses['O'] % 3;
			auto q = path == 0 ? model.evaluate(t, view, profile).value() :
			         path == 1 ? stage.evaluate(view, profile).value() :
			                     model.at_direction(view).value().evaluate(t, profile).value();
			if (c.check)
				for (auto& part : {model.evaluate(t, view, profile).value(), stage.evaluate(view, profile).value(),
				                   model.at_direction(view).value().evaluate(t, profile).value()})
					require(std::abs(part.alpha - q.alpha) < 1e-5f && linalg::length(part.mean - q.mean) < 1e-5f,
					        "7D slice");
			auto w = sh::TimeDomain{sh::TimeBasis::fourier, 0, 4}.weights(seconds, 3).value();
			constexpr std::array<double, 12> coefs{1.7, 0, 0, 0, 0, 0, .7, 0, 0, 0, .4, .4};
			auto signal = sh::TemporalSignal{1, coefs, w}
			                  .evaluate(geometry::Direction<double>{linalg::make_vec(
								  double(view.direction().coordinates()[0]), double(view.direction().coordinates()[1]),
								  double(view.direction().coordinates()[2]))})
			                  .value();
			float light = c.presses['L'] % 2 ? .5f : float(signal.value);
			S joint{q.id, conditional_geometry(q), q.alpha, {light, .29f, 1.f - light * .7f}};
			using G4 = Gaussian4D<float>;
			Element<G4::Joint, float> mean{};
			mean[0] = -2;
			mean[2] = 4;
			auto rot = G4::Plane::make(1, 3, c.presses['S'] % 2 ? -.6f : -.27f).value();
			auto spin = spin::Spin4<float>::lift(rot.matrix(), spin::canonical_lift).value();
			auto moving = G4::from_rotation(mean, linalg::make_vec(.28f, .22f, .13f, .87f), spin, .9f, 1).value();
			auto s = sample_at(moving, t, {.03f, .79f, .89f}).value();
			auto base = object(2, vec(.52f, 0, 4), vec(.36f, .14f, .22f), .88f, {1, .31f, .04f});
			TwistMotion<float> motion;
			motion.pivot = P{vec(0, 0, 4)};
			motion.base.angular = vec(0, 0, 2);
			auto rigid = sample_at(base, t, motion).value();
			return {s.bake(), rigid.bake(), joint, s.velocity->coordinates()};
		}
		Canvas at(const Controls& c, float time)
		{
			auto s = sample(c, time);
			Canvas canvas(c);
			float pan = eye_x(c, time);
			auto emit = [&](S point)
			{
				point.geometry.center = point.geometry.center + D{vec(-pan, 0, 0)};
				canvas.add(point);
			};
			for (auto p : {s.linear, s.rigid, s.joint})
				emit(p);
			if (!(c.presses['V'] % 2))
			{
				for (int i = 1; i <= 16; i++)
				{
					float dt = i * .085f;
					auto tail = sample(c, time - dt, time);
					for (auto p : {tail.linear, tail.rigid, tail.joint})
					{
						p.id += 3 * i;
						p.alpha *= .36f * (1.f - i / 17.f);
						p.geometry.factor = scale(p.geometry.factor, .21f);
						emit(p);
					}
				}
			}
			for (unsigned i = 0; i < 2; ++i)
			{
				float sign = i == 0 ? 1.f : -1.f;
				emit(object(60 + i, vec(0, -1.13f, 4 + sign * std::sin(time)), vec(.21f, .12f, .1f), 1,
				            i == 0 ? Color{1, 0, 0} : Color{0, 0, 1}));
			}
			return canvas;
		}
		void check(Controls c)
		{
			c.presses = {};
			c.angle = 0;
			auto s = sample(c, .7f);
			auto p = sample(c, .7f);
			require(linalg::length((s.joint.geometry.center - p.joint.geometry.center).coordinates()) == 0, "pause");
			c.angle += .8f;
			auto changed = sample(c, .7f);
			require(linalg::length((s.joint.geometry.center - changed.joint.geometry.center).coordinates()) > .001f,
			        "orbit");
			++c.presses['I'];
			auto invalid = sample(c, .7f);
			require(linalg::length((invalid.joint.geometry.center - changed.joint.geometry.center).coordinates()) == 0,
			        "failed covariance edit");
			c.presses = {};
			c.angle = .65f;
			auto exact = sample(c, .8f);
			++c.presses['A'];
			require(std::abs(exact.joint.alpha - sample(c, .8f).joint.alpha) > .001f, "opacity profiles");
			c.width = 83;
			c.height = 61;
			c.check = false;
			for (float t : {-.35f, .35f})
			{
				auto image = at(c, t);
				auto gpu = gs_gpu::render(image.rows, c.width, c.height);
				auto cpu = image.cpu("");
				float error = 0;
				for (size_t i = 0; i < cpu.rgba.size(); ++i)
					for (unsigned j = 0; j < 4; j++)
						error = std::max(error, std::abs(cpu.rgba[i][j] - gpu.rgba[i][j]));
				require(error < 2e-4f, "dynamic CPU/GPU mismatch");
				auto red = std::find_if(image.rows.begin(), image.rows.end(),
				                        [](auto p)
				                        {
											return p.id == 60;
										});
				auto blue = std::find_if(image.rows.begin(), image.rows.end(),
				                         [](auto p)
				                         {
											 return p.id == 61;
										 });
				require(red != image.rows.end() && blue != image.rows.end() && ((red < blue) == (t < 0)),
				        "exposure order");
			}
		}
	} // namespace
	Frame draw(const Controls& c)
	{
		if (c.check)
			check(c);
		bool gpu = c.presses['G'] % 2;
		float duration = c.presses['E'] % 2 ? .64f : 0;
		float readout = c.presses['W'] % 2 ? .35f : 0;
		Shutter<float> shutter{c.time - duration / 2, duration, readout, false, 3};
		auto state = sample(c, c.time);
		Frame frame{c.width, c.height, std::vector<Pixel>(size_t(c.width) * c.height), gpu ? "Vulkan" : "CPU"};
		frame.info += " | 4D / twist / 7D | t=" + std::to_string(c.time) +
		              " vy=" + std::to_string(state.velocity[1] * std::cos(c.time)) +
		              " | T D B coupling O order R AGR A opacity E W shutter G GPU";
		if (c.presses['I'] % 2)
			frame.info = "Rejected non-SPD edit | " + frame.info;
		auto step = readout ? 1u : c.height;
		for (unsigned row = 0; row < c.height; row += step)
		{
			auto nodes = shutter.row(row, c.height).value();
			for (auto [t, w] : nodes.nodes())
			{
				auto canvas = at(c, t);
				std::vector<Pixel> rgba;
				if (gpu)
				{
					for (auto& p : canvas.rows)
						p.y -= row;
					rgba = gs_gpu::render(canvas.rows, c.width, step).rgba;
				}
				else
					rgba = canvas.cpu("", row, row + step).rgba;
				for (size_t i = 0; i < rgba.size(); i++)
					for (unsigned j = 0; j < 4; j++)
						frame.rgba[size_t(row) * c.width + i][j] += w * rgba[i][j];
			}
		}
		return frame;
	}
} // namespace demo
