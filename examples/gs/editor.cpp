#include "almond/math/fields/gaussian_field.hpp"
#include "canvas.hpp"
namespace demo
{
	namespace
	{
		using Kernel = probability::GaussianKernel<VectorSpace<3>, float>;
		Kernel kernel(const S& s)
		{
			return Kernel::from_factor(s.geometry.center.coordinates(), s.geometry.factor).value();
		}
		std::vector<S> scene(const Controls& c, SourceId selected)
		{
			std::vector<S> objects;
			Selection keep{{24, 0}, {}};
			for (unsigned i = 0; i < 24; i++)
			{
				float a = i * std::numbers::pi_v<float> / 12;
				auto s = object(100 + i, vec(1.7f * std::cos(a), 1.2f * std::sin(a), 4), vec(.24f, .11f, .22f), .89f,
				                {.14f + .1f * std::sin(a), .38f + .25f * std::cos(a), .94f});
				if (!(c.presses['X'] % 2) ||
				    in_halfspace(s.geometry, geometry::Normal<float>{vec(1, 0, 0)}, .9f, 2.f, Crop::center).value())
					keep.rows.push_back(i);
				objects.push_back(s);
			}
			auto remap = compact(keep, keep.order).value();
			std::vector<S> result;
			for (auto i : remap.to_source)
			{
				auto s = objects[i];
				if (s.id == selected)
				{
					float angle = .35f * (c.presses['R'] % 18) + c.angle;
					auto rotation = linalg::Givens<VectorSpace<3>, float>::make(0, 1, angle)->matrix();
					auto j = scale(rotation, 1 + .26f * (c.presses['S'] % 5));
					j(1, 0) += .45f * (c.presses['D'] % 3);
					s.geometry = transform_about(s.geometry, j, P{vec(-.8f, 0, 4)}).value();
					s.alpha *= 1.f - .22f * (c.presses['A'] % 5);
					s.rgb = c.presses['C'] % 2 ? Color{.04f, 1, .46f} : Color{1, .38f, .04f};
				}
				result.push_back(s);
			}
			if (c.presses['M'] % 2 && result.size() > 1)
			{
				std::vector<S> simplified;
				for (size_t i = 0; i < result.size();)
				{
					if (i + 1 == result.size() || result[i].id == selected || result[i + 1].id == selected)
					{
						simplified.push_back(result[i++]);
						continue;
					}
					auto a = result[i++], b = result[i++];
					std::array<ClusterMember<float>, 2> group{
						{{kernel(a), 1, a.alpha, a.rgb}, {kernel(b), 1, b.alpha, b.rgb}}};
					auto merged = merge_cluster<float, void>(group, ClusterWeight::mass).value();
					simplified.push_back({a.id, merged.geometry_value(), merged.merged.alpha, merged.merged.rgb});
				}
				return simplified;
			}
			return result;
		}
	} // namespace
	Frame draw(const Controls& c)
	{
		SourceId selected = 100 + (12 + c.presses['N']) % 24;
		if (c.check)
		{
			Controls a{};
			a.presses['X'] = 1;
			auto before = scene(a, 112);
			++a.presses['R'];
			++a.presses['S'];
			++a.presses['C'];
			++a.presses['A'];
			auto after = scene(a, 112);
			require(before.size() < 24 && before.size() == after.size(), "crop");
			bool found = false;
			for (size_t i = 0; i < after.size(); i++)
			{
				const auto& p = before[i];
				const auto& q = after[i];
				bool changed = p.rgb != q.rgb || p.alpha != q.alpha ||
				               linalg::length((p.geometry.center - q.geometry.center).coordinates()) > 0 ||
				               linalg::frobenius_norm(p.geometry.factor - q.geometry.factor) > 0;
				require(q.id == p.id && changed == (p.id == 112), "stable ID after compaction");
				found |= changed;
			}
			require(found, "lost ID");
			++a.presses['M'];
			require(scene(a, 112).size() < after.size(), "LOD");
		}
		Canvas canvas(c);
		std::vector<fields::GaussianTerm<VectorSpace<3>, float>> terms;
		auto list = scene(c, selected);
		for (const auto& s : list)
		{
			canvas.add(s);
			terms.push_back({kernel(s), s.alpha});
		}
		auto frame = canvas.cpu("CPU | ID " + std::to_string(selected) +
		                        " | N next X crop R pivot S scale C color A alpha D shear M merge H field");
		if (c.presses['H'] % 2)
		{
			fields::GaussianField<VectorSpace<3>, float> field{terms};
			for (unsigned y = 0; y < c.height; ++y)
				for (unsigned x = 0; x < c.width; ++x)
				{
					auto v = field.evaluate(canvas.ray(x, y).at(4).coordinates()).value().value;
					frame.rgba[y * c.width + x] = {v * v, .6f * v, .2f * v, 1 - std::exp(-2 * v)};
				}
		}
		return frame;
	}
} // namespace demo
