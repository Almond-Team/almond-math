#pragma once
namespace almond::math::tests
{
	auto spectral_consumers() -> bool;
	auto clifford_fourier() -> bool;
	auto random_fields() -> bool;
	auto point_processes() -> bool;
	auto chain_statistics() -> bool;
	auto finite_chains() -> bool;
	auto spherical_details() -> bool;
	auto wavelet_mesh() -> bool;
	auto wavelet_grid() -> bool;
	auto fft_schedule() -> bool;
	auto device_factors() -> bool;
	auto fft_products() -> bool;
	auto fft_chebyshev() -> bool;
	auto cosine_fft() -> bool;
	auto split_fft() -> bool;
	auto tensor_fft() -> bool;
	auto real_fft() -> bool;
	auto complex_fft() -> bool;
	auto direct_fourier() -> bool;
	auto fourier_layout() -> bool;
} // namespace almond::math::tests
