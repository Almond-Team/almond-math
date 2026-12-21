#include "almond/math/discrete/spin_transform.hpp"
namespace almond::math::discrete
{
	SpinResult<ExampleField> from_example(const Complex& c, const Metric& m, const SurfaceDirac& op, Positions x,
	                                      Positions example)
	{
		if (op.topology != c.revision() || op.metric != m.version)
			return spin_error(SpinError::stale);
		if (!inspect(c).valid())
			return spin_error(SpinError::topology);
		auto old = fit_frames(c, m, x);
		if (!old)
			return std::unexpected(old.error());
		Spinors rotation;
		for (Id i = 0; i < c.count(2); ++i)
		{
			auto fit = fit_face(c, m, i, example);
			if (!fit)
				return std::unexpected(fit.error());
			rotation.push_back(linalg::conjugate((*old)[i]) * fit->frame *
			                   std::sqrt(.5 * (fit->largest + fit->smallest)));
		}
		std::vector<bool> seen(rotation.size());
		Spinors mu(x.size());
		for (Id root = 0; root < rotation.size(); ++root)
		{
			if (seen[root])
				continue;
			std::vector<Id> queue{root};
			seen[root] = true;
			for (Id k = 0; k < queue.size(); ++k)
			{
				Id i = queue[k];
				for (auto v : c.face(i))
					mu[v] = mu[v] + rotation[i] * (m.faces[i].area / (3 * m.area[v]));
				for (auto e : c.cell(2, i).boundary)
					for (auto f : c.cell(1, e.id).cofaces)
					{
						Id j = f.id;
						if (j == i)
							continue;
						double alignment = inner(rotation[i], rotation[j]);
						if (std::abs(alignment) <= 1e-12 * length(rotation[i]) * length(rotation[j]))
							return spin_error(SpinError::ambiguous, 1, e.id);
						if (seen[j])
						{
							if (alignment < 0)
								return spin_error(SpinError::not_lifted, 1, e.id);
							continue;
						}
						if (alignment < 0)
							rotation[j] = -rotation[j];
						seen[j] = true;
						queue.push_back(j);
					}
			}
		}
		auto rho = op.density_change(mu);
		if (!rho)
			return std::unexpected(rho.error());
		return ExampleField{std::move(mu), std::move(*rho)};
	}
} // namespace almond::math::discrete
