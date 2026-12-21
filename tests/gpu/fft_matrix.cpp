#ifdef ALMOND_TEST_VKFFT
#include <complex>
#include <numbers>

#include "../comparison/providers.hpp"
#include "fft_host.hpp"
#include "suite.hpp"
namespace gpu_tests
{
	namespace matrix
	{
		using namespace almond::math::gpu::fft;
		namespace sp = almond::math::spectral;
		using C = std::complex<double>;
		using Shape = std::array<U, 3>;
		using Kind = sp::Transform;
		using Dir = sp::Direction;
		using Norm = sp::Normalization;
		struct Scenario
		{
			Description desc;
			View input{}, output{};
			bool inplace{};
			std::string_view signal = "noise";
		};
		auto address(View v, U x, U y, U z, U b) -> std::size_t
		{
			return std::size_t(v.stride[0]) * x + std::size_t(v.stride[1]) * y + std::size_t(v.stride[2]) * z +
			       std::size_t(v.stride[3]) * b;
		}
		template <class F>
		void visit(const Description& d, F fn)
		{
			auto [nx, ny, nz] = d.shape;
			std::size_t j = 0;
			for (U b = 0; b < d.batch; b++)
				for (U z = 0; z < nz; z++)
					for (U y = 0; y < ny; y++)
						for (U x = 0; x < nx; x++)
							fn(x, y, z, b, j++);
		}
		struct Case
		{
			Scenario scenario;
			Plan plan;
			Words input;
			std::vector<C> gold;
			double energy{};
			Case(const device::Context& ctx, Scenario s)
				: scenario(s), plan(Plan::make(s.desc, ctx.caps, s.input, s.output).value())
			{
				auto d = s.desc;
				auto [nx, ny, nz] = d.shape;
				const auto points = std::size_t(nx) * ny * nz;
				gold.resize(points * d.batch);
				input.resize(plan.lifetime(Slot::input).bytes / 4, 0xdeadbeefu);
				const auto opts = d.transform;
				const bool half = opts.kind == Kind::c2r;
				U seed = 123456789;
				auto random = [&]()
				{
					seed = 1664525u * seed + 1013904223u;
					return float(seed >> 8) * 0x1p-23f - 1.f;
				};
				auto bits = [](double val)
				{
					return std::bit_cast<U>(float(val));
				};
				visit(d,
				      [&](U x, U y, U z, U b, std::size_t j)
				      {
						  float re = random(), im = random();
						  if (s.signal == "zero")
						  {
							  re = im = 0;
						  }
						  if (s.signal == "constant")
						  {
							  re = .75f;
							  im = 0;
						  }
						  if (s.signal == "impulse")
						  {
							  re = x == 1 % nx && y == 1 % ny && z == 1 % nz ? float(b + 1) : 0.f;
							  im = 0;
						  }
						  if (s.signal == "mode")
						  {
							  double t = 2 * std::numbers::pi * (double(x) / nx + double(y) / ny + double(z) / nz);
							  re = float(std::cos(t));
							  im = float(std::sin(t));
						  }
						  const auto k = address(plan.input_view(), x, y, z, b);
						  if (opts.kind == Kind::r2c)
						  {
							  im = 0;
							  input[k] = bits(re);
						  }
						  auto value = C{re, im};
						  if (half)
						  {
							  const auto mirror =
								  ((std::size_t(b) * nz + (nz - z) % nz) * ny + (ny - y) % ny) * nx + (nx - x) % nx;
							  if (mirror == j)
								  value.imag(0);
							  else if (j > mirror)
								  value = std::conj(gold[mirror]);
						  }
						  if (opts.kind != Kind::r2c && (!half || x <= nx / 2))
						  {
							  input[2 * k] = bits(value.real());
							  input[2 * k + 1] = bits(value.imag());
						  }
						  gold[j] = value;
						  energy += std::norm(value);
					  });
				const auto scale = sp::normalization_factor(opts, points);
				energy *= double(points) * scale * scale;
				almond::math::tests::reference_fft(gold, d.shape, d.batch, opts.direction == Dir::inverse, scale);
			}
			void compare(const device::Observation& run, std::string_view variant,
			             std::string_view backend = "almond") const
			{
				require(!run.status && run.result.size() == plan.result().bytes / 4, "device spectrum rejected");
				const auto& d = scenario.desc;
				const auto [nx, ny, nz] = d.shape;
				const auto opts = d.transform;
				const auto real = opts.kind == Kind::c2r, half = opts.kind == Kind::r2c;
				std::size_t worst = 0, checked = 0;
				double max_err = 0, max_phase = 0, squared = 0, actual_energy = 0, peak = 0;
				for (auto z : gold)
					peak = std::max(peak, std::abs(z));
				std::vector<bool> live;
				if (scenario.inplace || scenario.output.stride[0])
					live.resize(run.result.size());
				visit(d,
				      [&](U x, U y, U z, U b, std::size_t j)
				      {
						  if (half && x > nx / 2)
							  return;
						  auto k = address(plan.output_view(), x, y, z, b) * (real ? 1 : 2);
						  auto read = [&](auto i)
						  {
							  if (!live.empty())
								  live.at(i) = true;
							  return double(std::bit_cast<float>(run.result.at(i)));
						  };
						  C actual{read(k), real ? 0. : read(k + 1)};
						  const auto reference = gold[j];
						  const auto diff = std::abs(reference - actual);
						  require(std::isfinite(diff), "non-finite output");
						  if (diff > max_err)
						  {
							  worst = j;
							  max_err = diff;
						  }
						  const auto weight = half && x && x * 2 != nx ? 2. : 1.;
						  squared += weight * diff * diff;
						  actual_energy += weight * std::norm(actual);
						  if (std::abs(reference) > peak * 1.e-3 && peak > 0)
							  max_phase = std::max(max_phase, std::abs(std::arg(actual * std::conj(reference))));
						  ++checked;
					  });
				// VkFFT transforms the half spectrum in place before shortening each row.
				// Its former Nyquist pair belongs to the destructive input, never to the red zone.
				if (backend == "vkfft" && scenario.inplace && real)
					visit(d,
					      [&](U x, U y, U z, U b, std::size_t)
					      {
							  if (x <= nx / 2)
							  {
								  auto k = address(plan.input_view(), x, y, z, b) * 2;
								  live.at(k) = true;
								  live.at(k + 1) = true;
							  }
						  });
				for (std::size_t j = 0; j < live.size(); j++)
					if (!live[j])
						require(run.result[j] == (scenario.inplace ? input[j] : 0xcdcdcdcdu), "FFT padding");
				const double relative = energy ? std::sqrt(squared / energy) : std::sqrt(squared);
				const auto energy_error = std::abs(actual_energy - energy) / (energy ? energy : 1.);
				const bool good =
					relative < 8.e-6 && max_err < 3.e-5 * std::max(peak, 1.) && energy_error < 2.e-5 && max_phase < .01;
				std::cout << "spectrum\t" << backend << '\t' << variant << '\t' << nx << '\t' << ny << '\t' << nz
				          << '\t' << d.batch << '\t' << U(opts.kind) << '\t' << U(opts.direction) << '\t'
				          << U(opts.normalization) << '\t' << scenario.signal << '\t' << scenario.inplace << '\t'
				          << d.transpose << '\t' << checked << '\t' << max_err << '\t' << worst << '\t' << relative
				          << '\t' << max_phase << '\t' << energy_error << '\t' << run.dispatches << '\t'
				          << run.workspace << '\t' << good << '\t' << peak << '\t' << run.allocations << '\t'
				          << run.allocated << '\t' << d.balanced << '\t' << d.fuse_phase << '\t' << input.size() * 4
				          << '\t' << run.result.size() * 4 << '\t' << run.adapter << std::endl;
				if (run.timings.size() > 1)
				{
					std::cout << "timing\t" << run.compile_us << '\t' << run.timings.front().setup << '\n';
					for (std::size_t i = 0; i < run.timings.size(); ++i)
					{
						const auto& t = run.timings[i];
						std::cout << "sample\t" << i << '\t' << t.upload << '\t' << t.submit << '\t' << t.wait << '\t'
						          << t.read << '\t' << t.exchange << '\t';
						if (t.gpu)
							std::cout << *t.gpu;
						else
							std::cout << "unavailable";
						std::cout << '\n';
					}
				}
				require(good, "spectrum against FP64");
			}
		};
		constexpr std::array shapes{
			Shape{1, 1, 1},       Shape{7, 1, 1},       Shape{16, 1, 1},      Shape{63, 1, 1},     Shape{64, 1, 1},
			Shape{65, 1, 1},      Shape{257, 1, 1},     Shape{1024, 1, 1},    Shape{4096, 1, 1},   Shape{65536, 1, 1},
			Shape{65537, 1, 1},   Shape{1048576, 1, 1}, Shape{256, 256, 1},   Shape{512, 512, 1},  Shape{1024, 1024, 1},
			Shape{2048, 2048, 1}, Shape{1920, 1080, 1}, Shape{1536, 1024, 1}, Shape{1009, 769, 1}, Shape{32, 32, 32},
			Shape{64, 64, 64},    Shape{128, 128, 128}};
		constexpr std::array transforms{sp::Options{}, sp::Options{Kind::c2c, Dir::inverse}, sp::Options{Kind::r2c},
		                                sp::Options{Kind::c2r, Dir::inverse}};
		void run(Suite& s, std::string_view mode)
		{
			auto ctx = s.host.context();
			unsigned cases = 0;
			const bool paired = mode == "paired" || mode == "quick";
			bool failed = false;
			auto execute = [&](Scenario scenario)
			{
				Case c{ctx, scenario};
				if (paired && !scenario.desc.transpose && scenario.desc.balanced && scenario.desc.fuse_phase)
				{
					try
					{
						auto original = device::vkfft(ctx, c.plan, c.input, mode == "paired" ? 33 : 1, false);
						c.compare(original, "glslang", "vkfft");
					}
					catch (const std::exception& e)
					{
						auto [x, y, z] = scenario.desc.shape;
						std::cout << "unavailable\tvkfft\t" << x << '\t' << y << '\t' << z << '\t'
						          << U(scenario.desc.transform.kind) << '\t' << e.what() << std::endl;
						failed = true;
					}
				}
				if (mode == "quick")
				{
					++cases;
					return;
				}
				for (auto variant : {"source", "ir"})
				{
					const auto path = s.root / "precise-column" / variant;
					auto observed =
						device::execute(ctx, path, c.plan, c.input, mode == "paired" ? 33 : 1, scenario.inplace);
					c.compare(observed, variant);
					++cases;
				}
			};
			if (mode == "edge")
			{
				for (auto n : {1u, 65536u, 65537u, 1048576u})
				{
					Scenario row{{{n, 1, 1}, 1, n == 1 ? transforms[0] : transforms[3]}};
					Case c{ctx, row};
					auto vk = device::vkfft(ctx, c.plan, c.input, 3, false);
					c.compare(vk, "glslang", "vkfft");
					++cases;
				}
			}
			if (mode == "vkcontrol")
			{
				for (bool inplace : {false, true})
					for (auto shape : {Shape{8, 1, 1}, Shape{7, 3, 1}, Shape{16, 4, 2}})
						for (auto op : transforms)
						{
							Scenario row{{shape, 2, op}};
							row.signal = "impulse";
							if (inplace)
							{
								row.desc.transform.placement = almond::math::storage::Placement::allow_exact;
								row.inplace = true;
								auto [x, y, z] = shape;
								auto pitch = op.kind == Kind::c2c ? x : x / 2 + 1;
								auto layout = [&](U w) -> View
								{
									return {{1, w, w * y, w * y * z}};
								};
								row.input = layout(op.kind == Kind::r2c ? 2 * pitch : pitch);
								row.output = layout(op.kind == Kind::c2r ? 2 * pitch : pitch);
							}
							Case c{ctx, row};
							auto vk = device::vkfft(ctx, c.plan, c.input, 1, inplace);
							c.compare(vk, "glslang", "vkfft");
							++cases;
						}
			}
			if (paired || mode == "all" || mode == "lines" || mode == "volumes")
			{
				for (auto shape : shapes)
				{
					if ((mode == "lines" && shape[1] > 1) || (mode == "volumes" && shape[1] == 1))
						continue;
					for (auto options : transforms)
					{
						Scenario row{{shape, 1, options}};
						execute(row);
						if (paired && shape == Shape{1048576, 1, 1} && options.kind == Kind::c2c &&
						    options.direction == Dir::forward)
						{
							for (bool balanced : {true, false})
								for (bool fuse : {true, false})
									if (!balanced || !fuse)
									{
										Scenario alt = row;
										alt.desc.balanced = balanced;
										alt.desc.fuse_phase = fuse;
										execute(alt);
									}
						}
						if (shape[1] > 1 && mode != "quick")
						{
							row.desc.transpose = true;
							execute(row);
						}
					}
				}
			}
			if (paired || mode == "all" || mode == "extras")
			{
				for (auto options : transforms)
					for (auto shape : {Shape{4096, 1, 1}, Shape{256, 1, 1}, Shape{16, 1, 1}})
						execute({{shape, 65536 / shape[0], options}});
				if (paired)
				{
					require(!failed, "incomplete comparison");
					return;
				}
				for (auto options : transforms)
					for (auto n : {63u, 64u, 65u, 256u})
					{
						U rows = n == 256 ? 256 : 1;
						options.placement = almond::math::storage::Placement::allow_exact;
						Scenario row{{{n, rows, 1}, 2, options}};
						row.inplace = true;
						auto pitch = n / 2 + 3;
						auto layout = [&](U w) -> View
						{
							return {{1, w, w * rows, w * rows + 4 * w}};
						};
						row.input = layout(options.kind == Kind::r2c ? pitch * 2 :
						                   options.kind == Kind::c2c ? n + 3 :
						                                               pitch);
						row.output = layout(options.kind == Kind::c2r ? pitch * 2 :
						                    options.kind == Kind::c2c ? n + 3 :
						                                                pitch);
						execute(row);
					}
				for (auto norm : {Norm::backward, Norm::forward, Norm::ortho, Norm::none})
					for (auto op : transforms)
					{
						op.normalization = norm;
						Scenario row{{{32, 3, 1}, 3, op}};
						row.input = {{2, 70, 210, 220}};
						row.output = {{3, 112, 336, 340}};
						execute(row);
					}
				for (auto signal : {"zero", "mode", "constant", "impulse"})
					for (auto op : transforms)
					{
						Scenario row{{{257, 1, 1}, 1, op}};
						row.signal = signal;
						execute(row);
					}
			}
			require(cases > 0, "unknown FFT matrix");
		}
	} // namespace matrix
	void fft_matrix(Suite& s, std::string_view mode)
	{
		matrix::run(s, mode);
	}
} // namespace gpu_tests
#endif
