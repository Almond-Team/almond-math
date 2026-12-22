#include <filesystem>
#include <iomanip>
#include <numbers>
#include <tuple>

#include "almond/math/gs/filtering.hpp"
#include "almond/math/gs/projection.hpp"
#include "gpu.hpp"
#include "ply.hpp"
#include "window.hpp"

namespace demo
{
	namespace
	{
		using namespace almond::math;
		using namespace almond::math::geometry;
		using namespace almond::math::gs;
		using F = ply::Space;
		using Color = std::array<float, 3>;
		using Scene = ply::Scene;
		using V = linalg::Vec3<float, F>;
		constexpr ClipConvention convention{Handedness::left, DepthRange::zero_to_one, DepthOrder::forward};
		constexpr std::array modes{"RGB", "axes", "normals", "SH residual", "depth", "covariance"};
		constexpr std::array filters{"compensated", "original", "dilate", "min variance"};

		auto vector(float x, float y, float z) -> V
		{
			return linalg::make_vec<float, F>(x, y, z);
		}

		// Braided, view-dependent ribbons. Unequal scales make the orientation
		// and footprint diagnostics visible without any file on disk.
		auto procedural() -> Scene
		{
			Scene result{3, {}};
			constexpr float pi = std::numbers::pi_v<float>;
			for (unsigned i = 0; i < 384; ++i)
			{
				const float t = 2 * pi * float(i) / 384;
				for (unsigned j = 0; j < 5; ++j)
				{
					float wave = 3 * t + float(j) * .25f;
					float r = 1.35f + .5f * std::cos(wave);
					float x = r * std::cos(2 * t), y = r * std::sin(2 * t), z = .7f * std::sin(wave);
					float a = t + pi * .25f;
					Parameters<float, F> params{Point<float, F>{vector(x, y, z)},
					                            vector(-2.2f, -3.15f, -3.85f),
					                            {std::cos(a), 0, 0, std::sin(a)},
					                            .75f};
					auto& v = result.vertices.emplace_back(ply::Vertex{activate(params).value(), {}});
					float b = .5f + .5f * std::sin(wave + .4f);
					v.color[0] = {(.95f - .92f * b - .5f) * 3.5449f, (.28f + .47f * b - .5f) * 3.5449f,
					              (.12f + .8f * b - .5f) * 3.5449f};
					v.color[2] = {.15f, .12f, .18f};
					v.color[3] = {.24f, .1f, -.21f};
					v.color[6] = {.08f, .18f, .12f};
					v.color[12] = {-.15f * std::cos(t), .1f * std::sin(t), .15f * std::cos(t)};
				}
			}
			return result;
		}

		auto project_scene(const Scene& scene, const Controls& c) -> std::vector<gs_gpu::Splat>
		{
			const float width = float(c.width), height = float(c.height);
			const float focal = 1.35f * std::min(width, height) * c.zoom;
			const auto eye = perspective_intrinsics<convention>(
								 CameraIntrinsics<float>{focal, focal, width * .5f, height * .5f, width, height,
								                         ScreenY::down, PixelCenters::half_integer},
								 .01f, 100.f)
			                     .value();
			const Viewport<float> vp{0, 0, width, height, ScreenY::down};
			auto lo = scene.vertices.front().shape.center.coordinates(), hi = lo;
			float radius{};
			for (auto& particle : scene.vertices)
				for (unsigned k = 0; k < 3; ++k)
				{
					const auto v = particle.shape.center.coordinates()[k];
					lo[k] = std::min(lo[k], v);
					hi[k] = std::max(hi[k], v);
					radius = std::max(radius, particle.shape.scale[k]);
				}
			const auto center = scale(lo, .5f) + scale(hi, .5f);
			for (unsigned k = 0; k < 3; ++k)
				radius = std::max(radius, hi[k] - center[k]);
			if (!(radius > 0) || !std::isfinite(radius))
				throw std::runtime_error("Invalid scene bounds");
			float angle = c.angle + .35f * c.time, cs = std::cos(angle), sn = std::sin(angle);
			auto view = linalg::identity<VectorSpace<3, F>, float>();
			view(0, 0) = view(2, 2) = cs;
			view(0, 2) = sn;
			view(2, 0) = -sn;
			const unsigned degree = scene.degree - c.presses['L'] % (scene.degree + 1);
			constexpr std::array filterModes{ScreenFilter::compensated, ScreenFilter::original, ScreenFilter::dilate,
			                                 ScreenFilter::minimum_variance};
			const auto filter = filterModes[c.presses['F'] % filters.size()];
			std::vector<gs_gpu::Splat> result;
			result.reserve(scene.vertices.size());
			for (unsigned id = 0; id < scene.vertices.size(); ++id)
			{
				const auto& v = scene.vertices[id];
				auto p = scale(v.shape.center.coordinates() - center, 1.f / radius);
				auto direction = Direction<float, F>{p + vector(-sn * 3.5f, 0, cs * 3.5f)};
				auto color = evaluate_sh(v.color, degree, direction, Transfer::graphdeco).value();
				auto g = v.shape.geometry_value();
				auto cameraPosition = vector(cs * p[0] + sn * p[2], p[1], 3.5f - sn * p[0] + cs * p[2]);
				g.center = Point<float, F>{cameraPosition};
				g.factor = scale(linalg::compose(view, g.factor), 1.f / radius);
				auto projected = ewa(eye, g, vp);
				if (!projected || !projected->covariance)
					throw std::runtime_error("Cannot project PLY row " + std::to_string(id));
				auto filtered = filter_screen(*projected->covariance, filter, .3f);
				if (!filtered)
					throw std::runtime_error("Degenerate PLY row " + std::to_string(id));
				auto cov = filtered->covariance;
				const auto q = make_conic(cov).value();
				switch (c.presses['V'] % modes.size())
				{
					case 1:
					case 2:
						{
							bool normal = c.presses['V'] % modes.size() == 2;
							unsigned axis = 0;
							for (unsigned k = 1; k < 3; ++k)
								if (normal ? v.shape.scale[k] < v.shape.scale[axis] :
								             v.shape.scale[k] > v.shape.scale[axis])
									axis = k;
							const float sign = normal && g.factor(2, axis) > 0 ? -1.f : 1.f;
							for (unsigned k = 0; k < 3; ++k)
							{
								float value = sign * g.factor(k, axis) * radius / v.shape.scale[axis];
								color[k] = normal ? .5f + .5f * value : std::abs(value);
							}
							break;
						}
					case 3:
						{
							auto dc = evaluate_sh(v.color, 0, direction, Transfer::graphdeco).value();
							for (unsigned k = 0; k < 3; ++k)
								color[k] = std::clamp(.5f + 2.f * (color[k] - dc[k]), 0.f, 1.f);
							break;
						}
					case 4:
						{
							float depth = std::clamp((cameraPosition[2] - 2.f) / 3.f, 0.f, 1.f);
							color = {1 - depth, .2f + .5f * (1 - depth), depth};
							break;
						}
					case 5:
						{
							float trace = cov.xx + cov.yy;
							color = {cov.xx / trace, .5f + cov.xy / trace, cov.yy / trace};
							break;
						}
				}
				result.push_back({projected->x, projected->y, cameraPosition[2], v.shape.alpha * filtered->peak_scale,
				                  q.xx, q.xy, q.yy, color[0], color[1], color[2], id});
			}
			return result;
		}

		auto fixture() -> Scene
		{
			Scene result{1, {}};
			for (unsigned i = 0; i < 3; ++i)
			{
				const float x = i == 0 ? -.25f : i == 1 ? .25f : 0.f;
				const auto raw = Parameters<float, F>{Point<float, F>{vector(x, i == 2 ? .25f : 0.f, -.5f * x)},
				                                      vector(-1.5f, -2.f, -3.f),
				                                      {1.f, 0, 0, -2 * x},
				                                      1.f};
				auto& v = result.vertices.emplace_back(ply::Vertex{activate(raw).value(), {}});
				v.color[0] = i == 0 ? Color{1, -1, -.5f} : i == 1 ? Color{-1, 1, -.5f} : Color{-1, -.5f, 1};
				for (unsigned j = 0; j < 9; ++j)
					v.color[1 + j % 3][j / 3] = float(1 + j) / 10.f;
			}
			return result;
		}
		void verify_import()
		{
			namespace fs = std::filesystem;
			auto dir = fs::current_path();
			while (dir.has_parent_path() && dir != dir.parent_path() &&
			       !fs::exists(dir / "examples/gs/fixtures/graphdeco.ply"))
				dir = dir.parent_path();
			std::ifstream input(dir / "examples/gs/fixtures/graphdeco.ply");
			if (!input)
				throw std::runtime_error("Missing examples/gs/fixtures/graphdeco.ply");
			const std::string text{std::istreambuf_iterator<char>(input), {}};
			auto invalid = [](const std::string& data, std::string_view expected)
			{
				try
				{
					std::istringstream stream(data);
					(void)ply::read(stream);
				}
				catch (const std::runtime_error& error)
				{
					if (std::string_view(error.what()).find(expected) != std::string_view::npos)
						return;
					throw;
				}
				throw std::runtime_error("Accepted malformed PLY");
			};
			auto bad = text;
			bad.replace(bad.find("f_rest_4"), 8, "f_rest_8");
			invalid(bad, "f_rest_4");
			invalid(text.substr(0, text.find_last_of(" ")), "rot_3");
			bad = text;
			bad.replace(bad.find("vertex 3"), 8, "vertex 999999999");
			invalid(bad, "vertex count");
			std::istringstream stream(text);
			auto loaded = ply::read(stream);
			auto split = text.find("end_header\n") + 11;
			auto binary = text.substr(0, split);
			binary.replace(binary.find("ascii"), 5, "binary_little_endian");
			std::istringstream values(text.substr(split));
			float value{};
			while (values >> value)
				binary.append(reinterpret_cast<const char*>(&value), sizeof(value));
			std::istringstream bytes(binary);
			auto packed = ply::read(bytes);
			invalid(binary.substr(0, binary.size() - 1), "rot_3");
			Controls test;
			test.width = 79;
			test.height = 47;
			test.angle = .5f;
			auto control = project_scene(fixture(), test);
			auto compare = [&](const Scene& scene)
			{
				auto projected = project_scene(scene, test);
				if (scene.degree != 1 || projected.size() != control.size())
					throw std::runtime_error("PLY fixture shape mismatch");
				for (unsigned i = 0; i < projected.size(); ++i)
				{
					const auto& a = projected[i];
					const auto& b = control[i];
					if (a.id != b.id || a.x != b.x || a.y != b.y || a.depth != b.depth || a.qxx != b.qxx ||
					    a.qxy != b.qxy || a.qyy != b.qyy || a.r != b.r || a.g != b.g || a.b != b.b ||
					    a.alpha != b.alpha)
						throw std::runtime_error("PLY fixture SH or geometry mismatch");
				}
			};
			compare(loaded);
			compare(packed);
			auto image = gs_gpu::render(control, test.width, test.height);
			if (image.visible != control.size())
				throw std::runtime_error("PLY visible count");
			std::sort(control.begin(), control.end(),
			          [](auto& a, auto& b)
			          {
						  return std::tie(a.depth, a.id) < std::tie(b.depth, b.id);
					  });
			for (unsigned y = 0; y < test.height; ++y)
				for (unsigned x = 0; x < test.width; ++x)
				{
					std::array<double, 4> ref{};
					for (auto& s : control)
					{
						double u = x + .5 - s.x, v = y + .5 - s.y;
						double a = s.alpha * std::exp(-.5 * (s.qxx * u * u + 2 * s.qxy * u * v + s.qyy * v * v));
						if (a < 1.f / 255.f)
							continue;
						double w = a * (1 - ref[3]);
						ref[0] += w * s.r;
						ref[1] += w * s.g;
						ref[2] += w * s.b;
						ref[3] += w;
					}
					for (unsigned channel = 0; channel < 4; ++channel)
						if (!(std::abs(image.rgba[y * test.width + x][channel] - ref[channel]) < 1e-5))
							throw std::runtime_error("PLY viewer mismatch against depth-sorted CPU");
				}
		}
	} // namespace

	auto draw(const Controls& controls) -> Frame
	{
		if (controls.check)
			verify_import();
		static thread_local std::string path;
		static thread_local Scene scene;
		static thread_local unsigned reload{};
		if (scene.vertices.empty() || path != controls.file || reload != controls.presses['R'])
		{
			scene = controls.file.empty() ? procedural() : ply::load(controls.file);
			path = controls.file;
			reload = controls.presses['R'];
		}
		auto projected = project_scene(scene, controls);
		auto result = gs_gpu::render(projected, controls.width, controls.height);
		std::ostringstream label;
		label << "Viewer | " << result.visible << "/" << projected.size() << " | "
		      << modes[controls.presses['V'] % modes.size()] << " | SH"
		      << scene.degree - controls.presses['L'] % (scene.degree + 1) << " | "
		      << filters[controls.presses['F'] % filters.size()] << " | " << std::fixed << std::setprecision(1)
		      << "sort/bin/raster us " << result.sort_us << "/" << result.bin_us << "/" << result.raster_us << " | "
		      << result.device;
		return {controls.width, controls.height, std::move(result.rgba), label.str()};
	}
} // namespace demo
