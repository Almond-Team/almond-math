#include "almond/math/batch/splat_pass.hpp"
namespace
{
	using namespace almond::math;
	namespace bg = batch::gs;
	using namespace almond::math::gs;
	constexpr size_t n = 33;
	using P = geometry::Point<float>;
	using D = geometry::Displacement<float>;
	using G = Geometry<float>;
	using A = geometry::Affine<float, void>;
	using V = linalg::Vec3<float>;
	using S = Splat<float>;
	using linalg::make_vec;
	constexpr geometry::ClipConvention clip{geometry::Handedness::left, geometry::DepthRange::zero_to_one,
	                                        geometry::DepthOrder::forward};
	using View = bg::View<float, clip>;

	bool centers()
	{
		using Data = std::array<std::array<float, n>, 3>;
		Data src{}, ref{}, out{};
		for (size_t i = 0; i < n; ++i)
			for (size_t j = 0; j < 3; j++)
				src[j][i] = float(i + j);
		A a{linalg::identity<VectorSpace<3>, float>(), D{make_vec(1.f, -2.f, 3.f)}};
		a.linear(0, 1) = .5f;
		a.linear(2, 0) = -.25f;
		if (!bg::transform_centers(a, {src[0], src[1], src[2]}, {ref[0], ref[1], ref[2]}, bg::Path::scalar))
			return false;
		for (auto path : {bg::Path::simd, bg::Path::automatic})
		{
			out = src;
			if (!bg::transform_centers(a, {out[0], out[1], out[2]}, {out[0], out[1], out[2]}, path) || out != ref)
				return false;
		}
		return ref[2][32] == 29.f && !bg::transform_centers(a, {src[0], src[1], src[2]}, {src[1], out[1], out[2]});
	}
	template <class T>
	auto read(const T& a)
	{
		using E = typename T::value_type;
		return StridedSpan<const E>::make(std::span(a), a.size()).value();
	}
	bool layouts()
	{
		std::array<Parameters<float>, n> raw{};
		std::array<bg::ParameterBlock<8>, 5> blocks{};
		std::array<std::array<float, n * 2>, 11> columns{};
		for (size_t i = 0; i < n; i++)
		{
			std::array<float, 11> row{float(i), 0, 1, 0, .1f, 0, 1, 0, 0, 0, .3f};
			if (i == 2)
				row[6] = 0;
			for (size_t k = 0; k < 11; k++)
			{
				blocks[i / 8].columns[k][i % 8] = columns[k][i * 2] = row[k];
				columns[k][i * 2 + 1] = -999;
			}
			raw[i] = bg::decode(row);
		}
		std::array<bg::Result<Physical<float>>, n> aos{}, soa{}, blocked{};
		auto channels = [&]<size_t... I>(std::index_sequence<I...>)
		{
			return bg::Channels<float>{*StridedSpan<const float>::make(std::span<const float>(columns[I]), n, 2)...};
		}(std::make_index_sequence<11>());
		if (!bg::activate<8, float>(blocks, blocked) || !bg::activate<float>(channels, soa))
			return false;
		if (!bg::map_rows(read(raw), std::span(aos).first(n),
		                  [](auto& r, size_t)
		                  {
							  return activate(r);
						  }))
			return false;
		for (size_t i = 0; i < n; i++)
		{
			if (columns[10][i * 2 + 1] != -999)
				return false;
			for (auto p : {&soa[i], &blocked[i]})
			{
				if (aos[i].has_value() != p->has_value())
					return false;
				if (!*p)
				{
					if (i != 2 || p->error() != aos[i].error())
						return false;
					continue;
				}
				if ((*p)->center.coordinates()[0] != i || (*p)->alpha != aos[i]->alpha ||
				    (*p)->scale[1] != aos[i]->scale[1])
					return false;
			}
		}
		std::array<size_t, 2> pick{32, 1};
		return bg::map_rows(
				   read(raw), std::span(aos).first(2),
				   [](auto& r, size_t)
				   {
					   return activate(r);
				   },
				   pick) &&
		       aos[0]->center.coordinates()[0] == 32;
	}
	bool projection()
	{
		using U = TimeCondition;
		using Raw = ConditionalGaussian<VectorSpace<3>, U, float>;
		using Prep = PreparedConditional<VectorSpace<3>, U, float>;
		std::array<Raw, n> models{};
		for (size_t i = 0; i < n; i++)
		{
			auto& m = models[i];
			m.id = 100 + i;
			m.blocks.mean_x = make_vec(.01f * i, 0.f, 3.f);
			m.blocks.xx = linalg::identity<VectorSpace<3>, float>();
			m.blocks.uu(0, 0) = 1;
			m.blocks.xu(0, 0) = .1f;
		}
		models[0].blocks.uu(0, 0) = -1;
		models[1].alpha = 0;
		std::array<bg::Result<Prep>, n> prepared{};
		if (!bg::map_rows(read(models), std::span(prepared).first(n),
		                  [](auto& r, size_t)
		                  {
							  return r.prepare();
						  }))
			return false;
		if (prepared[0] || !prepared[n - 1])
			return false;
		std::array<bg::Projected<float>, n> pixels{};
		std::array<bg::Lane, n> lanes{};
		std::array<bg::Shading<float>, n> sh{};
		sh[1].degree = 99;
		sh[2].sh[0][0] = 1;
		std::array<size_t, n> work{};
		auto scratch = std::as_writable_bytes(std::span(work));
		auto size = bg::projection_workspace(n);
		if (bg::projection_workspace(SIZE_MAX) || size->bytes != scratch.size() || size->alignment != alignof(size_t))
			return false;
		Element<U, float> t{};
		t[0] = .5f;
		View view{
			geometry::perspective_intrinsics<clip, void, float>(
				{100, 100, 64, 64, 128, 128, geometry::ScreenY::down, geometry::PixelCenters::half_integer}, .1f, 40.f)
				.value(),
			{linalg::identity<VectorSpace<3>, float>(), {}},
			{0, 0, 128, 128, geometry::ScreenY::down},
			{},
			.1f,
			.01f};
		auto run = [&](auto memory)
		{
			return bg::project(
				std::span<const Raw>(models), view,
				[&](auto& m, auto&) -> bg::Result<S>
				{
					auto sample = m.evaluate(t);
					if (!sample)
						return std::unexpected(sample.error());
					return S{m.id, conditional_geometry(*sample), sample->alpha};
				},
				std::span(pixels).first(n), lanes, memory, sh);
		};
		pixels[0].row = 222;
		S boundary{0, G{P{make_vec(0.f, 0.f, 1.f)}}, view.threshold};
		if (bg::footprint(boundary, view).value())
			return false;
		auto shortfall = run(scratch.first(scratch.size() - 1));
		if (shortfall || shortfall.error() != bg::Error::insufficient_workspace || pixels[0].row != 222 ||
		    run(std::as_writable_bytes(std::span(models))))
			return false;
		for (float x : {0.f, .2f})
		{
			view.transform.translation = D{make_vec(-x, 0.f, 0.f)};
			view.eye = P{make_vec(x, 0.f, 0.f)};
			auto count = run(scratch);
			if (!count || *count != 31 || lanes[0].status != bg::Status::failed ||
			    lanes[1].status != bg::Status::culled || !lanes[0].error || lanes[1].error ||
			    pixels[0].source.rgb[0] < .28f)
				return false;
			for (size_t k = 0; k < *count; k++)
			{
				size_t i = k + 2;
				auto part = prepared[i]->evaluate(t);
				auto scalar = ewa(view.projection, view.transform, conditional_geometry(*part), view.viewport);
				if (pixels[k].row != i || pixels[k].source.id != i + 100 || pixels[k].ellipse.x != scalar->x ||
				    lanes[i].status != bg::Status::visible)
					return false;
			}
		}
		return true;
	}
	bool queries()
	{
		std::array<ParametricRay<float>, 2> rays{{{P{}, geometry::Direction<float>{make_vec(0.f, 0.f, 1.f)}}, {}}};
		G shape{P{make_vec(0.f, 0.f, 3.f)}};
		Surfel<float> disk{shape.center, D{make_vec(1.f, 0.f, 0.f)}, D{make_vec(0.f, 1.f, 0.f)}};
		std::array<bg::Result<RayEvaluation<float>>, 2> volume{};
		std::array<bg::Result<SurfelSample<float, void>>, 2> surface{};
		if (!bg::map_rows(read(rays), std::span(volume).first(2),
		                  [&](auto& ray, size_t)
		                  {
							  return evaluate_ray(shape, ray);
						  }) ||
		    !bg::map_rows(read(rays), std::span(surface).first(2),
		                  [&](auto& ray, size_t)
		                  {
							  return intersect_surfel(disk, ray);
						  }))
			return false;
		using X = VectorSpace<3>;
		auto kernel =
			probability::GaussianKernel<X, float>::from_factor(shape.center.coordinates(), shape.factor).value();
		std::array<fields::GaussianTerm<X, float>, 1> terms{{{kernel, 1}}};
		fields::GaussianField<X, float> field{terms};
		std::array<V, 2> points{shape.center.coordinates(), V{}};
		std::array<bg::Result<fields::GaussianSample<X, float>>, 2> samples{};
		return bg::map_rows(read(points), std::span(samples).first(2),
		                    [&](auto x, size_t)
		                    {
								return field.evaluate(x);
							}) &&
		       samples[0]->value == 1 && samples[1]->value < .1f && volume[0]->parameter == 3 &&
		       *surface[0]->depth == 3 && !volume[1] && !surface[1];
	}
} // namespace
bool gs_batch_tests()
{
	return centers() && layouts() && projection() && queries();
}
