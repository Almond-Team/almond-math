#include "almond/math/discrete/cochain.hpp"
#include "runtime_cases.hpp"
namespace almond::math::tests
{
	bool cochain_stokes()
	{
		using namespace discrete;
		using Q = linalg::Quat<double>;
		auto mesh = []()
		{
			return *Complex::make<4>(4, std::array<topology::Tet, 1>{topology::Tet{0, 2, 1, 3}});
		};
		auto c = mesh(), other = mesh();
		auto values = Cochain<0>::make(c, {1, 2, 3, 4}).value();
		if (values.add(*Cochain<0>::make(other, {1, 2, 3, 4})) || d(other, values))
			return false;
		auto t = d(c, values).value();
		auto rev = c.reversed(1, 1).value();
		auto tr = t.reorient(c, rev).value();
		if (tr.values()[1] != -t.values()[1])
			return false;
		topology::Chain edge(c.count(1), 2);
		auto q = t.pair(c, edge);
		edge[1] *= -1;
		if (q != tr.pair(rev, edge))
			return false;
		Vec v = linalg::make_vec(1., 2., 3.);
		auto vector = Cochain<0, Vec>::make(c, {v, v, v, v}).value();
		auto quat = Cochain<0, Q>::make(c, {Q{1, 2, 3, 4}, {}, {}, {}}).value();
		auto dv = d(c, vector).value();
		for (auto& x : dv.values())
			if (linalg::length(x) != 0)
				return false;
		auto dq = d(c, d(c, quat).value()).value();
		for (auto& x : dq.values())
			if (linalg::length(x.coefficients()) != 0)
				return false;
		for (auto s : {Side::primal, Side::dual})
		{
			auto a = incidence(c, 0, s).value(), b = incidence(c, 1, s).value(), f = incidence(c, 2, s).value();
			if (sp::multiply(b, a)->nnz() || sp::multiply(f, b)->nnz())
				return false;
		}
		auto rel = Relative::boundary(c).value();
		if (incidence(c, 2, Side::primal, rel)->nnz() != 0)
			return false;
		auto stokes = [&]<Id K>()
		{
			sp::Vector x(c.count(K));
			for (Id i = 0; i < x.size(); ++i)
				x[i] = double(i + 3);
			auto form = Cochain<K>::make(c, x).value();
			topology::Chain chain(c.count(K + 1), 1);
			chain[0] = -3;
			return d(c, form)->pair(c, chain) == form.pair(c, *topology::boundary(c, K + 1, chain)) &&
			       incidence(c, K)->apply(x).value() == d(c, form)->values();
		};
		return stokes.operator()<0>() && stokes.operator()<1>() && stokes.operator()<2>();
	}
} // namespace almond::math::tests
