#include <stdexcept>

#include "almond/math/discrete/spin_transform.hpp"
namespace almond::math::discrete
{
	sp::Vector pack(std::span<const Quaternion> q)
	{
		sp::Vector x(q.size() * 4);
		for (Id i = 0; i < q.size(); ++i)
			for (Id j = 0; j < 4; ++j)
				x[4 * i + j] = q[i].coefficients()[j];
		return x;
	}
	Spinors unpack(sp::Input x)
	{
		if (x.size() % 4)
			throw std::invalid_argument("Incomplete WXYZ block");
		Spinors q(x.size() / 4);
		for (Id i = 0; i < q.size(); ++i)
			q[i] = {x[4 * i], x[4 * i + 1], x[4 * i + 2], x[4 * i + 3]};
		return q;
	}
	SpinResult<SurfaceDirac> SurfaceDirac::prepare(const Complex& c, const Metric& m, Positions x)
	{
		if (m.topology != c.revision())
			return spin_error(SpinError::stale);
		auto lengths = edge_lengths(c, x);
		if (!lengths)
			return spin_error(SpinError::rank);
		for (Id i = 0; i < lengths->size(); ++i)
			if (std::abs((*lengths)[i] - m.lengths[i]) > 1e-12 * m.lengths[i])
				return spin_error(SpinError::invalid, 1, i);
		sp::Triplets derivative, mean;
		sp::Vector mv, mf;
		for (double area : m.area)
			mv.insert(mv.end(), 4, area);
		for (Id i = 0; i < c.count(2); ++i)
		{
			auto v = c.face(i);
			auto area = m.faces[i].area;
			if (!(area > 0))
				return spin_error(SpinError::rank, 2, i);
			mf.insert(mf.end(), 4, area);
			for (Id a = 0; a < 3; ++a)
			{
				auto e = x[v[(a + 2) % 3]] - x[v[(a + 1) % 3]];
				if (!sp::quaternion_block(derivative, i, v[a], pure(e) * (-.5 / area)))
					return spin_error(SpinError::non_finite, 2, i);
				for (Id j = 0; j < 4; ++j)
					mean.push_back({4 * i + j, 4 * v[a] + j, 1. / 3});
			}
		}
		auto d = sp::Matrix::assemble(mf.size(), mv.size(), derivative);
		auto b = sp::Matrix::assemble(mf.size(), mv.size(), mean);
		if (!d || !b)
			return spin_error(SpinError::solver);
		return SurfaceDirac{c.revision(),
		                    m.version,
		                    std::move(*d),
		                    std::move(*b),
		                    sp::Matrix::diagonal(mv).value(),
		                    sp::Matrix::diagonal(mf).value()};
	}
	sp::Result<sp::Matrix> SurfaceDirac::adjoint(const sp::Matrix& x) const
	{
		if (x.rows() != d.rows() || x.cols() != d.cols())
			return std::unexpected(sp::Error::size);
		sp::Triplets t;
		x.each(
			[&](Id i, Id j, double v)
			{
				t.push_back({j, i, v * face_mass.at(i, i) / vertex_mass.at(j, j)});
			});
		return sp::Matrix::assemble(x.cols(), x.rows(), t);
	}
	SpinResult<sp::Vector> SurfaceDirac::density_change(std::span<const Quaternion> mu) const
	{
		auto values = pack(mu);
		auto dx = d.apply(values), avg = b.apply(values);
		if (!dx || !avg)
			return spin_error(SpinError::size);
		auto u = unpack(*dx), v = unpack(*avg);
		sp::Vector rho(u.size());
		for (Id i = 0; i < rho.size(); ++i)
		{
			auto den = inner(v[i], v[i]);
			if (!(den > 1e-28))
				return spin_error(SpinError::ambiguous, 2, i);
			rho[i] = inner(v[i], u[i]) / den;
		}
		return rho;
	}
	SpinResult<std::array<Quaternion, 2>> tangent_space(Vec a, Vec b)
	{
		if (!(std::abs(linalg::length(a) - 1) < 1e-12 && std::abs(linalg::length(b) - 1) < 1e-12))
			return spin_error(SpinError::invalid);
		std::array<Quaternion, 2> basis{};
		Id count = 0;
		for (Id i = 0; i < 4 && count < 2; ++i)
		{
			auto q = basis_spin(i);
			q = (q - pure(a) * q * pure(b)) * .5;
			for (Id j = 0; j < count; ++j)
				q = q - basis[j] * inner(q, basis[j]);
			if (length(q) > 1e-10)
				basis[count++] = unit(q);
		}
		if (count != 2)
			return spin_error(SpinError::rank);
		return basis;
	}
	SpinResult<SpinPencil> SpinPencil::prepare(const Complex& c, const SurfaceDirac& op, sp::Input rho,
	                                           std::span<const TangentCondition> conditions)
	{
		if (op.topology != c.revision())
			return spin_error(SpinError::stale);
		if (rho.size() != c.count(2))
			return spin_error(SpinError::size);
		auto info = inspect(c);
		if (!info.valid())
			return spin_error(SpinError::topology);
		std::map<Id, std::array<Quaternion, 2>> spaces;
		auto bd = Relative::boundary(c).value();
		for (auto& constraint : conditions)
		{
			auto i = constraint.vertex;
			if (i >= c.count(0) || !bd.excluded(0, i) || spaces.contains(i))
				return spin_error(SpinError::constraint, 0, i);
			auto basis = tangent_space(constraint.tangent, constraint.target);
			if (!basis)
				return spin_error(SpinError::constraint, 0, i);
			spaces.emplace(i, *basis);
		}
		SpinPencil p;
		p.components = info.components;
		p.area.resize(p.components);
		for (Id i = 0; i < c.count(0); ++i)
			p.area[info.vertex_component[i]] += op.vertex_mass.at(4 * i, 4 * i);
		p.topology = c.revision();
		sp::Triplets columns;
		sp::Vector mass;
		for (Id i = 0; i < c.count(0); ++i)
		{
			auto it = spaces.find(i);
			for (Id k = 0; k < (it == spaces.end() ? 4u : 2u); ++k)
			{
				auto q = it == spaces.end() ? basis_spin(k) : it->second[k];
				for (Id j = 0; j < 4; ++j)
					if (q.coefficients()[j] != 0)
						columns.push_back({4 * i + j, mass.size(), q.coefficients()[j]});
				mass.push_back(op.vertex_mass.at(4 * i, 4 * i));
				p.component.push_back(info.vertex_component[i]);
			}
		}
		p.basis = sp::Matrix::assemble(op.d.cols(), mass.size(), columns).value();
		p.mass = sp::Matrix::diagonal(mass).value();
		sp::Triplets terms;
		op.b.each(
			[&](Id i, Id j, double a)
			{
				terms.push_back({i, j, rho[i / 4] * a});
			});
		auto change = sp::Matrix::assemble(op.b.rows(), op.b.cols(), terms);
		if (!change)
			return spin_error(SpinError::non_finite);
		auto shifted = sp::combine(op.d, 1, *change, -1);
		if (!shifted)
			return spin_error(SpinError::non_finite);
		auto a = sp::multiply(*shifted, p.basis);
		if (!a)
			return spin_error(SpinError::non_finite);
		p.a = std::move(*a);
		auto b = sp::multiply(op.b, p.basis);
		auto ma = sp::multiply(op.face_mass, p.a);
		if (!b || !ma)
			return spin_error(SpinError::solver);
		auto h = sp::multiply(p.a.transposed(), *ma), s = sp::multiply(b->transposed(), *ma);
		if (!h || !s)
			return spin_error(SpinError::solver);
		p.h = std::move(*h);
		p.s = std::move(*s);
		return p;
	}
} // namespace almond::math::discrete
