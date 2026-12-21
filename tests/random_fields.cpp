#include "almond/math/batch/fields.hpp"
#include "almond/math/gp/regression.hpp"
#include "cases/harmonics.hpp"
#include "fourier_cases.hpp"
namespace almond::math::tests
{
	auto random_fields() -> bool
	{
		using namespace gp;
		using namespace cases::harmonics;
		constexpr Revision v{1, 1, 1}, changed{1, 2, 1};
		std::array<double, 1> a{.4}, b{.8};
		if (Kernel{Kind::rbf, 1, 0}(a, b) || Kernel{Kind::periodic, 1, 1, -1}(a, b) || Kernel{Kind::constant, -1}(a, b))
			return false;
		for (auto kind : {Kind::constant, Kind::white, Kind::linear, Kind::rbf, Kind::periodic,
		                  Kind::rational_quadratic, Kind::matern12, Kind::matern32, Kind::matern52})
		{
			Kernel base{kind, 1.4, .75, 1.2};
			if (std::abs(base(a, a)->covariance - 1.4 * (kind == Kind::linear ? .16 : 1.)) > 1.e-12 ||
			    base(a, b)->covariance != base(b, a)->covariance)
				return false;
			auto kernel = sum(product(base, Kernel{Kind::constant}), Kernel{Kind::white, .1});
			if (kernel(a, b)->covariance != base(a, b)->covariance)
				return false;
			auto gram = [](Kernel k, auto member)
			{
				Vector g;
				for (auto u : {.1, .4, .7, 1.})
					for (auto w : {.1, .4, .7, 1.})
						g.push_back(k(std::array{u}, std::array{w}).value().*member);
				return g;
			};
			auto train = [&](Kernel k)
			{
				Model model;
				model.prepare(gram(k, &Value::covariance), Vector(4, .25), 0, v).value();
				model.update(Vector{1, 2, 3, 4}, Vector(4), v).value();
				return model;
			};
			auto model = train(base);
			for (auto [param, gradient] : {std::pair{&Kernel::variance, &Value::variance_gradient},
			                               std::pair{&Kernel::length, &Value::length_gradient},
			                               std::pair{&Kernel::shape, &Value::shape_gradient}})
			{
				auto lo = base, hi = base;
				lo.*param -= 1e-5;
				hi.*param += 1e-5;
				auto fd = (train(hi).log_likelihood(v).value() - train(lo).log_likelihood(v).value()) / 2e-5;
				if (std::abs(fd - model.derivative(gram(base, gradient), v).value()) > 2.e-6)
					return false;
			}
		}
		auto sphere = Features::spherical(directions, Vector{1, .5}, 1).value();
		if (Features::spherical(directions, Vector{-1}, 1) || sphere.synthesize(Vector(4), 2))
			return false;
		if (std::abs(sphere.covariance(0, 0).value() - 2.5 / (4 * std::numbers::pi)) > 1.e-12)
			return false;
		for (auto channels : {0uz, 1uz, 7uz, 17uz})
			for (bool planar : {false, true})
			{
				const auto rows = std::max(sphere.size(), sphere.modes());
				const auto step = planar ? std::max(2 * channels, 2uz) : 2uz, col = planar ? 2uz : 2 * rows;
				Vector a(2 * channels * rows, -5), b(a);
				auto src = MatrixView<double>::make(std::span(a), sphere.modes(), channels, step, col).value();
				auto dst = MatrixView<double>::make(std::span(b), sphere.size(), channels, step, col).value();
				auto input =
					MatrixView<const double>::make(std::span<const double>(a), sphere.modes(), channels, step, col)
						.value();
				auto overlap = MatrixView<double>::make(std::span(a), sphere.size(), channels, step, col).value();
				for (std::size_t j = 0; j < channels; ++j)
					for (std::size_t k = 0; k < 4; ++k)
						src(k, j) = double(j + 1) * double(k);
				const auto before = a;
				if ((channels != 0 && batch::synthesize(sphere, 1, input, overlap)) || a != before ||
				    batch::synthesize(sphere, 2, input, dst) || !batch::synthesize(sphere, 1, input, dst))
					return false;
				for (std::size_t j = 0; j < channels; ++j)
				{
					Vector z(4);
					for (std::size_t k = 0; k < 4; ++k)
						z[k] = src(k, j);
					const auto expected = sphere.synthesize(z, 1).value();
					for (std::size_t k = 0; k < sphere.size(); ++k)
						if (std::abs(dst(k, j) - expected[k]) > 1.e-13)
							return false;
				}
				for (std::size_t k = 1; k < b.size(); k += 2)
					if (b[k] != -5)
						return false;
			}
		linalg::sparse::Spectrum spec;
		spec.values = {2, 2};
		spec.modes = {{1, 0}, {0, 1}};
		spec.right_confirmed = true;
		spec.boundaries = {0, 2};
		spec.mass = linalg::sparse::Matrix::diagonal(Vector{1, 1}).value();
		auto band = surface_spectrum::prefix(spec, 2, surface_spectrum::Cut::reject, {}).value();
		auto lhs = Features::surface(spec, band, Vector{.7}, 2).value();
		spec.modes = {{.6, .8}, {-.8, .6}};
		auto rhs = Features::surface(spec, band, Vector{.7}, 2).value();
		for (unsigned i = 0; i < 2; ++i)
			for (unsigned j = 0; j < 2; ++j)
				if (std::abs(lhs.covariance(i, j).value() - rhs.covariance(i, j).value()) > 1e-14)
					return false;
		Vector bad;
		for (unsigned i = 0; i < 4; i++)
			for (unsigned j = 0; j < 4; j++)
			{
				unsigned k = (i + 4 - j) % 4;
				bad.push_back(k == 0 ? 1. : k == 2 ? .4096 : .8);
			}
		if (std::abs(bad[0] - bad[1] + bad[2] - bad[3] + .1904) > 1.e-13 || DrawFactor::make(bad, 4))
			return false;
		Model model;
		if (model.prepare(bad, Vector(4, 1), 0, v))
			return false;
		Vector one{1}, zero{0};
		model.prepare(one, one, 0, v).value();
		model.update(Vector{2}, zero, v).value();
		auto out = model.predict(one, one, zero, one, v).value();
		if (std::abs(out.mean[0] - 1) > 1.e-14 || std::abs(out.latent[0] - .5) > 1.e-14 ||
		    std::abs(out.observation[0] - 1.5) > 1.e-14 || std::abs(model.derivative(one, v).value() - .25) > 1.e-14)
			return false;
		model.update(Vector{3}, zero, v).value();
		Model fresh;
		fresh.prepare(one, one, 0, v).value();
		fresh.update(Vector{3}, zero, v).value();
		if (model.log_likelihood(v) != fresh.log_likelihood(v) || model.factorizations() != 1 ||
		    model.predict(one, one, zero, one, changed) || model.update(one, zero, changed))
			return false;
		if (model.prepare(Vector(4, 1), Vector(2), 0, changed) || !model.ready(v))
			return false;
		model.prepare(Vector(4, 1), Vector(2), .01, changed).value();
		if (model.jitter() != .01 || model.ready(v) || model.ready(changed) || model.factorizations() != 2)
			return false;
		auto posterior = fresh.predict(Vector{1, .5}, Vector{1, .5, .5, 1}, Vector(2), Vector(2), v).value();
		if (fresh.predict_mean(Vector{1, .5}, Vector(2), v).value() != posterior.mean ||
		    fresh.predict_mean(Vector{1, .5}, Vector(2), changed) || fresh.predict_mean(one, Vector(2), v) ||
		    fresh.predict_mean(Vector{NAN}, Vector(1), v))
			return false;
		Vector result(2), row{1, .5}, prior(2);
		if (!fresh.predict_mean_into(row, prior, v, result) || result != posterior.mean ||
		    fresh.predict_mean_into(row, prior, v, row) || fresh.predict_mean_into(row, prior, v, prior) ||
		    fresh.predict_mean_into(row, prior, v, std::span(result).first(1)) || row[0] != 1 ||
		    result != posterior.mean)
			return false;
		auto factor = posterior.factor().value();
		if (std::abs(posterior.covariance[1] - .25) > 1.e-14 || factor.rank != 2)
			return false;
		double sx = 0, sy = 0, cross = 0;
		for (unsigned i = 0; i < 16384; ++i)
		{
			auto sample = factor.draw(posterior.mean, {123456789, 2}, {i}).value();
			double x = sample[0] - posterior.mean[0], y = sample[1] - posterior.mean[1];
			sx += x;
			sy += y;
			cross += x * y;
		}
		return std::abs(sx / 16384) < .04 && std::abs(sy / 16384) < .04 && std::abs(cross / 16384 - .25) < .04;
	}
} // namespace almond::math::tests
