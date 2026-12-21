#include <numeric>

#include "almond/math/wavelet/mesh.hpp"
#include "cases/discrete.hpp"
#include "fourier_cases.hpp"
namespace almond::math::tests
{
	namespace
	{
		using namespace topology;
		struct Refinement
		{
			std::vector<Id> mid;
			std::vector<Face> children;
			explicit Refinement(const Complex& parent) : mid(parent.count(1))
			{
				std::iota(mid.begin(), mid.end(), parent.count(0));
				for (Id i = 0; i < parent.count(2); ++i)
				{
					auto f = parent.face(i);
					Face inner{};
					for (int j = 0; j < 3; j++)
						inner[j] = mid[parent.find(Edge{f[j], f[(j + 1) % 3]}).value().id];
					for (int j = 0; j < 3; j++)
						children.push_back({f[j], inner[j], inner[(j + 2) % 3]});
					children.push_back(inner);
				}
			}
			auto build(const Complex& p) const
			{
				return Complex::surface(p.count(0) + mid.size(), children).value();
			}
		};
	} // namespace
	auto wavelet_mesh() -> bool
	{
		using wavelet::MeshLevel;
		cases::Mesh square(cases::square());
		auto& p = square.c;
		Refinement first(p);
		auto fine = first.build(p);
		Refinement second(fine);
		auto last = second.build(fine);
		std::vector<double> mass(last.count(0)), field(mass.size());
		for (Id i = 0; i < mass.size(); i++)
		{
			mass[i] = 1 + double(i % 3);
			field[i] = std::sin(double(i));
		}
		auto two = MeshLevel::make(fine, last, second.mid, mass).value();
		auto one = MeshLevel::make(p, fine, first.mid, two.mass()).value();
		if (one.detail_count() != 5)
			return false;
		auto mid = first.mid;
		std::swap(mid[0], mid[1]);
		if (MeshLevel::make(p, fine, mid, two.mass()))
			return false;
		mid[1] = mid[0];
		if (MeshLevel::make(p, fine, mid, two.mass()) ||
		    MeshLevel::make(p, fine, std::span(mid).subspan(1), two.mass()))
			return false;
		auto flipped = fine.reversed(2, 0).value();
		if (MeshLevel::make(p, flipped, first.mid, two.mass()))
			return false;
		auto coords = square.x;
		for (Id e = 0; e < p.count(1); ++e)
		{
			auto [a, b] = p.edge(e);
			auto v = coords[a];
			for (int j = 0; j < 3; j++)
				v[j] = .5 * (coords[a][j] + coords[b][j]);
			coords.push_back(v);
		}
		auto saved = coords;
		one.transform<discrete::Vec>(coords).value();
		for (Id i = 4; i < coords.size(); ++i)
			for (int j = 0; j < 3; j++)
				if (coords[i][j] != 0)
					return false;
		one.transform<discrete::Vec>(coords, true).value();
		for (Id i = 0; i < coords.size(); ++i)
			for (int j = 0; j < 3; j++)
				if (coords[i][j] != saved[i][j])
					return false;
		auto original = field;
		const auto integral = std::inner_product(mass.begin(), mass.end(), field.begin(), 0.);
		two.transform<double>(field).value();
		auto prefix = std::span(field).first(fine.count(0));
		one.transform<double>(prefix).value();
		if (std::abs(integral - std::inner_product(one.mass().begin(), one.mass().end(), field.begin(), 0.)) > 1.e-12)
			return false;
		one.transform<double>(prefix, true).value();
		two.transform<double>(field, true).value();
		for (Id j = 0; j < field.size(); ++j)
			if (std::abs(field[j] - original[j]) > 1.e-13)
				return false;
		// Independent face-corner chart indices duplicate a geometric edge.
		auto seam = Complex::surface(6, std::array{Face{0, 1, 2}, Face{3, 4, 5}}).value();
		Refinement split(seam);
		auto uv = MeshLevel::make(seam, split.build(seam), split.mid, std::vector<double>(12, 1.)).value();
		std::vector<double> values(12);
		values[split.mid[0]] = 1;
		values[split.mid[3]] = -2;
		auto before = values;
		uv.transform<double>(values).value();
		uv.transform<double>(values, true).value();
		return uv.detail_count() == 6 && values == before;
	}
} // namespace almond::math::tests
