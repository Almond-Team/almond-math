#include "../../examples/surface_light.hpp"
#include "google.hpp"

namespace spectral_controls
{
	namespace
	{
		using namespace almond::math;
		using P = geometry::Point<double>;
		using Mesh = geometry::MeshView<double>;
		using Table = sampling::SurfaceTable<>;
		enum class Layout
		{
			dense,
			stride,
			soa
		};
		struct Emitter
		{
			static constexpr unsigned side = 9, n = side * side;
			std::array<discrete::Vec, n> positions{};
			std::array<double, n> x{}, y{}, z{}, emission{};
			std::array<P, n> points{};
			std::array<P, 2uz * n> padded{};
			std::vector<unsigned> indices;
			topology::Complex active;
			discrete::Metric metric;
			discrete::Revisions revision;

			Emitter()
				: active(grid()), metric(discrete::Metric::from_positions(active, positions).value()),
				  revision{metric.topology, metric.version, 1, 1}
			{}
			auto grid() -> topology::Complex
			{
				std::vector<topology::Face> faces;
				for (unsigned i = 0; i < n; ++i)
				{
					x[i] = double(i % side) / 8;
					y[i] = double(i / side) / 8;
					positions[i] = linalg::make_vec(x[i], y[i], 0.);
					points[i] = padded[2uz * i] = P{positions[i]};
					emission[i] = 1 + x[i] + 2 * y[i];
					if (i % side == 8 || i / side == 8)
						continue;
					for (const std::array<unsigned, 3> f :
					     {std::array{i, i + 1, i + side}, std::array{i + side + 1, i + side, i + 1}})
					{
						faces.push_back({f[0], f[1], f[2]});
						indices.insert(indices.end(), f.begin(), f.end());
					}
				}
				return topology::Complex::surface(n, faces).value();
			}
			auto mesh(Layout layout) const
			{
				using View = geometry::PointSetView<const double>;
				const auto axis = [](const auto& a)
				{
					return *StridedSpan<const double>::make(std::span{a}, n);
				};
				const auto view =
					layout == Layout::soa ?
						*View::from_soa({axis(x), axis(y), axis(z)}) :
						View::from_aos(layout == Layout::dense ? *StridedSpan<const P>::make(std::span{points}, n) :
						                                         *StridedSpan<const P>::make(std::span{padded}, n, 2));
				return Mesh::make(view, std::span{indices}).value();
			}
		};
		auto emitter() -> const Emitter&
		{
			static const Emitter data{};
			return data;
		}
		template <Layout layout, bool light>
		struct Surface
		{
			static constexpr std::size_t calls = 1024, setup_allocations = 4,
										 required_bytes = 128 * (sizeof(std::size_t) + sizeof(double));
			// Barycentric products and weighted position, plus scalar P1 emission when enabled.
			static constexpr std::size_t model_flops = calls * (19 + (light ? 5 : 0));
			struct Plan
			{
				Mesh mesh;
				Table table;
			};
			static auto prepare(std::pmr::memory_resource& memory) -> Plan
			{
				const auto& e = emitter();
				auto mesh = e.mesh(layout);
				return {mesh, Table::make(e.active, e.metric, mesh, e.revision, memory).value()};
			}
			static auto run(const Plan& plan, cost::Counts* observer = nullptr)
			{
				const auto& e = emitter();
				std::array<double, 3> check{};
				const auto emission = *geometry::AttributeView<fields::Site::vertex, const double>::make(
					*StridedSpan<const double>::make(std::span{e.emission}, e.n), {e.n, 1});
				const P eye{linalg::make_vec(0., 0., 1.)};
				for (unsigned i = 0; i < calls; ++i)
				{
					const double choice = (double(i * 137uz % calls) + .5) / calls;
					const double u = (double((i / 128) % 8) + .5) / 8, v = .5;
					if constexpr (light)
					{
						const auto result = examples::sample_light(plan.table, plan.mesh, e.revision, emission, eye,
						                                           {2, 1}, choice, u, v)
						                        .value();
						check[0] += result.radiance;
						const double z = -result.incoming.coordinates()[2];
						check[1] += result.density.value() * z * z * z;
					}
					else
					{
						const auto hit = plan.table.sample(plan.mesh, e.revision, choice, u, v).value();
						check[0] +=
							hit.value.location.point.coordinates()[0] + hit.value.location.point.coordinates()[1];
						check[1] += hit.weight.value();
					}
					check[2] += 1;
				}
				if (observer)
					observer->calls += calls;
				return check;
			}
			static auto correct(const auto& x) -> bool
			{
				return std::abs(x[0] / calls - (light ? 2.5 : 1.)) < 1e-10 && std::abs(x[1] / calls - 1.) < 1e-10 &&
				       x[2] == calls;
			}
		};
		const auto registered = stages<Surface<Layout::dense, false>>("surface/dense") &&
		                        stages<Surface<Layout::stride, false>>("surface/stride") &&
		                        stages<Surface<Layout::soa, false>>("surface/soa") &&
		                        stages<Surface<Layout::dense, true>>("surface/dense/light") &&
		                        stages<Surface<Layout::stride, true>>("surface/stride/light") &&
		                        stages<Surface<Layout::soa, true>>("surface/soa/light");
	} // namespace
} // namespace spectral_controls
