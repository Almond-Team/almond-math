#pragma once

#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "almond/math/graph.hpp"
#include "almond/math/gs/appearance.hpp"
#include "almond/math/gs/conditional.hpp"
#include "almond/math/gs/projection.hpp"
#include "almond/math/gs/refinement.hpp"

namespace almond::math::gs
{
	/// A typed block pipeline for perspective projection with world-frame SH.
	/// Static and time-dependent blocks share outputs but have different edges.
	template <detail::SupportedCoefficient T, geometry::ClipConvention Convention, class F = void,
	          class Camera = geometry::frame::View>
	class SplatGraph
	{
		using Dynamic = Gaussian7D<T, F>;
		using Point = geometry::Point<T, F>;
		using Unit = geometry::UnitDirection<T, F>;
		using RGB = std::array<T, 3>;
		template <class A>
		using Result = std::expected<A, graph::Error>;
		template <class A>
		using Port = graph::Port<A>;
		using Status = std::expected<void, graph::Failure>;

	public:
		enum class Mode
		{
			stationary,
			conditional
		};
		struct Shape
		{
			SourceId id{};
			Geometry<T, F> geometry{};
			T alpha{1};
			typename Dynamic::Blocks joint{};
			GaussianClock<T> clock{};
			std::optional<Refinement<typename Dynamic::Joint, T>> refinement;
		};
		struct Appearance
		{
			SourceId id{};
			SHCoefficients<T> coefficients{};
			AppearanceFrame<T, F> frame{};
		};
		struct Revisions
		{
			std::uint64_t shapes{}, refinement{}, appearance{}, shape_order{}, appearance_order{};
			auto operator==(const Revisions&) const -> bool = default;
		};
		struct Block
		{
			std::vector<Shape> shapes;
			std::vector<Appearance> appearance;
			Revisions versions{};
		};
		struct Lens
		{
			linalg::LinearMap<VectorSpace<3, F>, VectorSpace<3, Camera>, T> world_to_camera;
			geometry::Projective<T, Convention, Camera> projection;
			geometry::Viewport<T> viewport{};
			T threshold = T(.001);
		};
		struct Style
		{
			unsigned degree{};
			Transfer transfer = Transfer::linear;
		};
		struct Projection
		{
			SourceId id;
			T x, y, alpha;
			ScreenCovariance<T> covariance;
			Ellipse<T> support;
		};
		struct Color
		{
			SourceId id;
			RGB rgb;
		};
		struct Output
		{
			std::vector<Projection> screen;
			std::vector<Color> colors;
		};
		struct Work
		{
			std::size_t prepare, time, view, condition, projection, color, camera;
			auto operator==(const Work&) const -> bool = default;
		};

	private:
		struct Prepared
		{
			SourceId id;
			T alpha;
			Geometry<T, F> geometry;
			std::optional<Dynamic> model;
		};
		struct AtTime
		{
			SourceId id;
			T alpha;
			Geometry<T, F> geometry;
			std::optional<typename Dynamic::TimeSlice> slice;
		};
		struct View
		{
			SourceId id;
			Unit direction;
		};
		struct Spatial
		{
			SourceId id;
			T alpha;
			Geometry<T, F> geometry;
		};
		struct CameraState
		{
			geometry::Affine<T, F, Camera> transform;
			Lens lens;
		};
		using Shapes = std::span<const Shape>;
		using Paint = std::span<const Appearance>;
		using PreparedBlock = std::vector<Prepared>;
		using TimeBlock = std::vector<AtTime>;
		using Views = std::vector<View>;
		using SpaceBlock = std::vector<Spatial>;
		using Screen = std::vector<Projection>;
		using Colors = std::vector<Color>;
		static auto prepare(Shapes rows, Mode mode) -> Result<PreparedBlock>
		{
			PreparedBlock result;
			result.reserve(rows.size());
			for (const auto& row : rows)
			{
				if (!conditioning_detail::valid_alpha(row.alpha))
					return std::unexpected(graph::Error::domain);
				Prepared entry{row.id, row.alpha, row.geometry, {}};
				if (mode == Mode::conditional)
				{
					auto b = row.joint;
					if (row.refinement)
					{
						auto updated = refine(b, *row.refinement);
						if (!updated)
							return std::unexpected(graph::Error::domain);
						b = *updated;
					}
					auto model = Dynamic::from_blocks(b, row.alpha, row.id, row.clock);
					if (!model)
						return std::unexpected(graph::Error::domain);
					entry.model = *model;
				}
				else if (row.refinement || !detail::finite(row.geometry.center.coordinates()) ||
				         !detail::finite(row.geometry.factor))
					return std::unexpected(graph::Error::domain);
				result.push_back(entry);
			}
			return result;
		}
		static auto sample_time(const PreparedBlock& rows, T seconds) -> Result<TimeBlock>
		{
			TimeBlock result;
			result.reserve(rows.size());
			for (const auto& row : rows)
			{
				AtTime value{row.id, row.alpha, row.geometry, {}};
				if (row.model)
				{
					auto stage = row.model->at_time(seconds);
					if (!stage)
						return std::unexpected(graph::Error::domain);
					value.slice = *stage;
					value.geometry.center = stage->anchor();
				}
				result.push_back(value);
			}
			return result;
		}
		static auto view(const TimeBlock& rows, const Point& camera) -> Result<Views>
		{
			Views result;
			result.reserve(rows.size());
			for (const auto& row : rows)
			{
				auto unit = perspective_condition(camera, row.geometry.center);
				if (!unit)
					return std::unexpected(graph::Error::domain);
				result.push_back({row.id, *unit});
			}
			return result;
		}
		static auto condition_view(const TimeBlock& rows, const Views& views, OpacityPolicy<T> profile)
			-> Result<SpaceBlock>
		{
			SpaceBlock result;
			result.reserve(rows.size());
			for (std::size_t i = 0; i < rows.size(); ++i)
			{
				const auto& row = rows[i];
				if (row.slice)
				{
					auto evaluated = row.slice->evaluate(views[i].direction, profile);
					if (!evaluated)
						return std::unexpected(graph::Error::domain);
					result.push_back({row.id, evaluated->alpha, conditional_geometry(*evaluated)});
				}
				else
					result.push_back({row.id, row.alpha, row.geometry});
			}
			return result;
		}
		static auto camera_state(const Point& camera, const Lens& lens) -> CameraState
		{
			return {{lens.world_to_camera,
			         geometry::Displacement<T, Camera>{-linalg::apply(lens.world_to_camera, camera.coordinates())}},
			        lens};
		}
		static auto project(const SpaceBlock& rows, const CameraState& camera) -> Result<Screen>
		{
			Screen result;
			result.reserve(rows.size());
			for (const auto& row : rows)
			{
				const auto e = ewa(camera.lens.projection, camera.transform, row.geometry, camera.lens.viewport);
				if (!e || !e->covariance)
					return std::unexpected(graph::Error::domain);
				auto bounds = support_ellipse(*e->covariance, e->x, e->y, row.alpha, camera.lens.threshold);
				if (!bounds)
					return std::unexpected(graph::Error::domain);
				result.push_back({row.id, e->x, e->y, row.alpha, *e->covariance, *bounds});
			}
			return result;
		}
		static auto shade(Paint colors, const Views& views, Style style) -> Result<Colors>
		{
			if (colors.size() != views.size() || style.degree > 3)
				return std::unexpected(graph::Error::shape);
			Colors result;
			result.reserve(colors.size());
			for (std::size_t i = 0; i < colors.size(); ++i)
			{
				if (colors[i].id != views[i].id)
					return std::unexpected(graph::Error::stale);
				auto rgb = evaluate_sh(colors[i].coefficients, style.degree, views[i].direction.direction(),
				                       style.transfer, colors[i].frame);
				if (!rgb)
					return std::unexpected(graph::Error::domain);
				result.push_back({colors[i].id, *rgb});
			}
			return result;
		}

		struct Ports
		{
			Port<Shapes> shapes;
			Port<Paint> paint;
			Port<Style> style;
			Port<PreparedBlock> preparation;
			Port<TimeBlock> time;
			Port<Views> view;
			Port<SpaceBlock> spatial;
			Port<Screen> screen;
			Port<Colors> colors;
		};
		struct Handles
		{
			Port<T> time;
			Port<Point> eye;
			Port<Lens> lens;
			Port<OpacityPolicy<T>> profile;
			Port<CameraState> camera;
			std::vector<Ports> blocks;
			std::vector<graph::NodeId> outputs;
		};

	public:
		using Plan = std::shared_ptr<const graph::Recording<Handles>>;

		[[nodiscard]] static auto direct(const Block& block, Mode mode, T seconds, Point eye, const Lens& lens,
		                                 Style style, OpacityPolicy<T> profile = {}) -> Result<Output>
		{
			if (block.versions.shape_order != block.versions.appearance_order)
				return std::unexpected(graph::Error::stale);
			auto prepared = prepare(block.shapes, mode);
			if (!prepared)
				return std::unexpected(prepared.error());
			auto time = sample_time(*prepared, seconds);
			if (!time)
				return std::unexpected(time.error());
			auto directions = view(*time, eye);
			if (!directions)
				return std::unexpected(directions.error());
			auto spatial = condition_view(*time, *directions, profile);
			if (!spatial)
				return std::unexpected(spatial.error());
			auto screen = project(*spatial, camera_state(eye, lens));
			if (!screen)
				return std::unexpected(screen.error());
			auto colors = shade(block.appearance, *directions, style);
			if (!colors)
				return std::unexpected(colors.error());
			return Output{std::move(*screen), std::move(*colors)};
		}

		[[nodiscard]] static auto record(std::span<const Mode> modes) -> std::expected<Plan, graph::Failure>
		{
			auto recorded = graph::record(
				[&](graph::Recorder& r)
				{
					Handles ports{};
					ports.time = r.input<T>("seconds");
					ports.eye = r.input<Point>("optical centre");
					ports.lens = r.input<Lens>("orientation and intrinsics");
					ports.profile = r.input<OpacityPolicy<T>>("visibility rule");
					ports.camera = r.apply<CameraState>("camera", camera_state, ports.eye, ports.lens);
					for (auto mode : modes)
					{
						Ports b{};
						b.shapes = r.input<Shapes>("geometry and AGR");
						b.paint = r.input<Paint>("SH channels");
						b.style = r.input<Style>("active degree and transfer");
						b.preparation = r.apply<PreparedBlock>(
							"prepare",
							[mode](Shapes rows)
							{
								return prepare(rows, mode);
							},
							b.shapes);
						if (mode == Mode::conditional)
							b.time = r.apply<TimeBlock>("slice at time", sample_time, b.preparation, ports.time);
						else
							b.time = r.apply<TimeBlock>(
								"static anchors",
								[](const PreparedBlock& rows)
								{
									return sample_time(rows, T{});
								},
								b.preparation);
						b.view = r.apply<Views>("world directions", view, b.time, ports.eye);
						if (mode == Mode::conditional)
							b.spatial =
								r.apply<SpaceBlock>("condition on view", condition_view, b.time, b.view, ports.profile);
						else
							b.spatial = r.apply<SpaceBlock>(
								"static shape",
								[](const TimeBlock& rows)
								{
									return condition_view(rows, {}, {});
								},
								b.time);
						b.screen = r.apply<Screen>("EWA and support", project, b.spatial, ports.camera);
						b.colors = r.apply<Colors>("world SH", shade, b.paint, b.view, b.style);
						ports.outputs.push_back(b.screen.node);
						ports.outputs.push_back(b.colors.node);
						ports.blocks.push_back(b);
					}
					return ports;
				});
			if (!recorded)
				return std::unexpected(recorded.error());
			return std::make_shared<const graph::Recording<Handles>>(std::move(*recorded));
		}

		class Context
		{
			struct Binding
			{
				std::weak_ptr<const Block> owner;
				Revisions versions{};
				const Shape* shape_data{};
				const Appearance* paint_data{};
				std::size_t size{};
				std::uint64_t shape_version{}, paint_version{};
			};

		public:
			explicit Context(Plan plan, std::size_t budget = 0)
				: plan_(std::move(plan)), execution_(plan_->plan), bindings_(plan_->ports.blocks.size())
			{
				pinned_.reserve(bindings_.size());
				execution_.set_budget(budget);
			}

			/// The caller increments the appropriate revision before each edit, and
			/// keeps channel storage stable during a run. Rebind after an edit.
			[[nodiscard]] auto bind(std::size_t i, const std::shared_ptr<const Block>& source) -> Status
			{
				published_ = false;
				if (i >= bindings_.size() || !source)
					return std::unexpected(graph::Failure{graph::Error::unknown, {}});
				const auto& ports = plan_->ports.blocks[i];
				auto& b = bindings_[i];
				const auto rev = source->versions;
				const auto n = source->shapes.size();
				if (source->appearance.size() != n)
					return std::unexpected(graph::Failure{graph::Error::shape, ports.paint.node});
				if (rev.shape_order != rev.appearance_order)
					return std::unexpected(graph::Failure{graph::Error::stale, ports.paint.node});
				const bool changed =
					b.owner.lock() != source || n != b.size || rev.shape_order != b.versions.shape_order;
				if (changed || source->shapes.data() != b.shape_data || rev.shapes != b.versions.shapes ||
				    rev.refinement != b.versions.refinement)
				{
					const auto ok = execution_.set_borrowed(ports.shapes, Shapes{source->shapes},
					                                        graph::Version{i, ++b.shape_version});
					if (!ok)
						return ok;
				}
				if (changed || source->appearance.data() != b.paint_data || rev.appearance != b.versions.appearance)
				{
					const auto ok = execution_.set_borrowed(ports.paint, Paint{source->appearance},
					                                        graph::Version{i, ++b.paint_version});
					if (!ok)
						return ok;
				}
				b.owner = source;
				b.versions = rev;
				b.shape_data = source->shapes.data();
				b.paint_data = source->appearance.data();
				b.size = n;
				return {};
			}
			[[nodiscard]] auto set_time(T seconds) -> Status
			{
				published_ = false;
				if (!std::isfinite(seconds))
					return std::unexpected(graph::Failure{graph::Error::domain, plan_->ports.time.node});
				return execution_.set(plan_->ports.time, seconds);
			}
			[[nodiscard]] auto set_profile(OpacityPolicy<T> profile) -> Status
			{
				published_ = false;
				return execution_.set(plan_->ports.profile, profile);
			}
			[[nodiscard]] auto set_style(std::size_t i, Style style) -> Status
			{
				published_ = false;
				if (i >= bindings_.size())
					return std::unexpected(graph::Failure{graph::Error::unknown, {}});
				return execution_.set(plan_->ports.blocks[i].style, style);
			}
			[[nodiscard]] auto set_eye(Point eye) -> Status
			{
				published_ = false;
				return execution_.set(plan_->ports.eye, eye);
			}
			[[nodiscard]] auto set_lens(const Lens& lens) -> Status
			{
				published_ = false;
				return execution_.set(plan_->ports.lens, lens);
			}
			void set_budget(std::size_t bytes)
			{
				execution_.set_budget(bytes);
			}
			void clear_cache()
			{
				execution_.clear_cache();
			}

			[[nodiscard]] auto run() -> Status
			{
				published_ = false;
				struct Release
				{
					std::vector<std::shared_ptr<const Block>>& owners;
					~Release()
					{
						owners.clear();
					}
				} release{pinned_};
				for (std::size_t i = 0; i < bindings_.size(); ++i)
				{
					const auto& b = bindings_[i];
					auto p = b.owner.lock();
					if (!p || p->versions != b.versions || p->shapes.data() != b.shape_data ||
					    p->appearance.data() != b.paint_data || p->shapes.size() != b.size ||
					    p->appearance.size() != b.size)
						return std::unexpected(graph::Failure{graph::Error::stale, plan_->ports.blocks[i].shapes.node});
					pinned_.push_back(std::move(p));
				}
				const auto run = execution_.run(plan_->ports.outputs);
				published_ = run.has_value();
				return run;
			}
			/// Borrowed spans expire at the next run or mutation. snapshot owns its buffers.
			struct Published
			{
				std::span<const Projection> screen;
				std::span<const Color> colors;
			};
			[[nodiscard]] auto read(std::size_t i) const& -> std::expected<Published, graph::Failure>
			{
				if (!published_ || i >= bindings_.size())
					return std::unexpected(graph::Failure{graph::Error::unbound, {}});
				const auto& ports = plan_->ports.blocks[i];
				auto screen = execution_.read_ref(ports.screen);
				auto colors = execution_.read_ref(ports.colors);
				if (!screen || !colors)
					return std::unexpected(!screen ? screen.error() : colors.error());
				return Published{screen->get(), colors->get()};
			}
			auto read(std::size_t) const&& -> std::expected<Published, graph::Failure> = delete;
			[[nodiscard]] auto snapshot(std::size_t i) const -> std::expected<Output, graph::Failure>
			{
				auto value = read(i);
				if (!value)
					return std::unexpected(value.error());
				return Output{{value->screen.begin(), value->screen.end()},
				              {value->colors.begin(), value->colors.end()}};
			}
			[[nodiscard]] auto statistics() const noexcept
			{
				return execution_.statistics();
			}
			[[nodiscard]] auto work(std::size_t i) const -> Work
			{
				const auto& p = plan_->ports.blocks.at(i);
				auto count = [&](auto port)
				{
					return execution_.evaluations(port.node);
				};
				return {count(p.preparation),      count(p.time),   count(p.view),
				        count(p.spatial),          count(p.screen), count(p.colors),
				        count(plan_->ports.camera)};
			}

		private:
			Plan plan_;
			graph::Execution execution_;
			std::vector<Binding> bindings_;
			std::vector<std::shared_ptr<const Block>> pinned_;
			bool published_{};
		};
	};
} // namespace almond::math::gs
