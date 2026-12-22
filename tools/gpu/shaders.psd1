@{
    Api = '1.1'
    Modules = @('types','numeric','differentiation','coefficients','polynomial','interpolation','quadrature','linalg','transforms','camera','color','packing','geometry','sampling','probability','ga/ega3','ga/pga3','ga/cga3','algebra_types','algebra_tensor','algebra_groups','pose','skinning','philox','sobol','categorical','distributions','statistics','geometric_sampling','mis','harmonics','harmonic_rotation','harmonic_filter','polarization','psh','fft_local','fft_dispatch','markov','fields','fractal_complex','fractal_orbits','fractal_projection','fractal_algebra','fractal_spatial','fractal_flame','fractal_zoom','fractal_sparse','gaussian','gaussian_conditioning','gs/records','gs/motion','gs/projection','gs/appearance')
    Variants = @('precise-column','precise-row','fast-column')
    Programs = @(
        @{ Name='splat_diff'; File='tests/gpu/shaders/splat_diff.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='splat_viewer'; File='examples/gs/viewer.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='splat_sample'; File='shaders/slang/gs/sample.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='splat_view'; File='shaders/slang/gs/view.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='splat_layout'; File='tests/gpu/shaders/splat_layout.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column','precise-row') }
        @{ Name='splat_local'; File='tests/gpu/shaders/splat_local.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column','fast-column') }
        @{ Name='fractal_sparse'; File='shaders/slang/fractals/sparse.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='fractal_zoom'; File='shaders/slang/fractals/zoom.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='fractal_flame32'; File='shaders/slang/fractals/flame.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column'); Defines=@('BLOCK_SIZE=32') }
        @{ Name='fractal_flame'; File='shaders/slang/fractals/flame.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='fractal_spatial'; File='shaders/slang/fractals/spatial.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='fractal_algebra'; File='shaders/slang/fractals/algebra.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='fractal_projection'; File='shaders/slang/fractals/projection.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column','precise-row') }
        @{ Name='fractal_orbit'; File='shaders/slang/fractals/orbit.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='fractal_local'; File='tests/gpu/shaders/fractal_local.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='fft_short'; File='shaders/slang/fft/fft_short.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='fft_transfer'; File='shaders/slang/fft/fft_transfer.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='fft_wide'; File='shaders/slang/fft/fft_blocks.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column'); Defines=@('FFT_WIDE=1') }
        @{ Name='fft_blocks'; File='shaders/slang/fft/fft_blocks.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='fft_local'; File='tests/gpu/shaders/fft_local.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='fft_exchange'; File='tests/gpu/shaders/fft_exchange.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='psh'; File='tests/gpu/shaders/psh.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='mueller'; File='tests/gpu/shaders/mueller.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='measure_sh_eval'; File='tests/gpu/measure/harmonics.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column'); Defines=@('SH_OP=0') }
        @{ Name='measure_sh_rotate'; File='tests/gpu/measure/harmonics.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column'); Defines=@('SH_OP=1') }
        @{ Name='measure_sh_project'; File='tests/gpu/measure/harmonics.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column'); Defines=@('SH_OP=2') }
        @{ Name='sh_filter'; File='tests/gpu/shaders/sh_filter.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='sh_diff'; File='tests/gpu/shaders/sh_diff.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='sh_rotation'; File='tests/gpu/shaders/sh_rotation.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='sh_basis'; File='tests/gpu/shaders/sh_basis.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='mis_weights'; File='tests/gpu/shaders/mis_weights.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='geometric_samples'; File='tests/gpu/shaders/geometric_samples.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column'); Defines=@('BLOCK_SIZE=64') }
        @{ Name='geometric_samples32'; File='tests/gpu/shaders/geometric_samples.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column'); Defines=@('BLOCK_SIZE=32') }
        @{ Name='statistics'; File='tests/gpu/shaders/statistics.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='distributions'; File='tests/gpu/shaders/distributions.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='categorical'; File='tests/gpu/shaders/categorical.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='sobol'; File='tests/gpu/shaders/sobol.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='markov'; File='tests/gpu/shaders/markov.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column'); Defines=@('BLOCK_SIZE=64') }
        @{ Name='markov32'; File='tests/gpu/shaders/markov.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column'); Defines=@('BLOCK_SIZE=32') }
        @{ Name='fields'; File='tests/gpu/shaders/fields.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='philox'; File='tests/gpu/shaders/philox.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column'); Defines=@('BLOCK_SIZE=64') }
        @{ Name='philox32'; File='tests/gpu/shaders/philox.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column'); Defines=@('BLOCK_SIZE=32') }
        @{ Name='area'; File='tests/gpu/shaders/area.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='foundations'; File='tests/gpu/shaders/foundations.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='volume'; File='tests/gpu/shaders/volume.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='algebra'; File='tests/gpu/shaders/algebra.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column','precise-row') }
        @{ Name='vertex'; File='examples/shaders/consumer.slang'; Stage='vertex'; Entry='vertexMain' }
        @{ Name='fragment'; File='examples/shaders/consumer.slang'; Stage='fragment'; Entry='fragmentMain' }
        @{ Name='copy32'; File='tests/gpu/shaders/copy.slang'; Stage='compute'; Entry='main'; Defines=@('GROUP_SIZE=32') }
        @{ Name='copy'; File='tests/gpu/shaders/copy.slang'; Stage='compute'; Entry='main'; Defines=@('GROUP_SIZE=64') }
        @{ Name='matrix'; File='tests/gpu/shaders/matrix.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column','precise-row') }
        @{ Name='layout'; File='tests/gpu/shaders/layout.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column','precise-row') }
        @{ Name='numeric'; File='tests/gpu/shaders/numeric.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column','fast-column') }
        @{ Name='shapes'; File='tests/gpu/shaders/shapes.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='linalg'; File='tests/gpu/shaders/linalg.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='transforms'; File='tests/gpu/shaders/transforms.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='camera_diff'; File='tests/gpu/shaders/camera_diff.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='camera_full'; File='tests/gpu/shaders/camera_diff.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column'); Defines=@('FULL_COVARIANCE=1') }
        @{ Name='measure_cov_diagonal'; File='tests/gpu/shaders/camera_diff.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column'); Defines=@('FULL_COVARIANCE=2') }
        @{ Name='measure_cov_full'; File='tests/gpu/shaders/camera_diff.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column'); Defines=@('FULL_COVARIANCE=3') }
        @{ Name='measure_cov_jvp'; File='tests/gpu/shaders/camera_diff.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column'); Defines=@('FULL_COVARIANCE=4') }
        @{ Name='measure_cov_vjp'; File='tests/gpu/shaders/camera_diff.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column'); Defines=@('FULL_COVARIANCE=5') }
        @{ Name='camera'; File='tests/gpu/shaders/camera.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='packing'; File='tests/gpu/shaders/packing.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='half'; File='tests/gpu/shaders/half.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='compact'; File='tests/gpu/shaders/compact.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='color'; File='tests/gpu/shaders/color.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='geometry'; File='tests/gpu/shaders/geometry.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='samples'; File='tests/gpu/shaders/samples.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column'); Defines=@('BLOCK_SIZE=64') }
        @{ Name='samples32'; File='tests/gpu/shaders/samples.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column'); Defines=@('BLOCK_SIZE=32') }
        @{ Name='blue'; File='tests/gpu/shaders/blue.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='variation'; File='examples/shaders/variation.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='ga'; File='tests/gpu/shaders/ga.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='measure_affine'; File='tests/gpu/measure/affine.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='measure_xyz'; File='tests/gpu/measure/affine_xyz.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='measure_normal'; File='tests/gpu/measure/normal.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='measure_camera'; File='tests/gpu/measure/camera.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='measure_pack'; File='tests/gpu/measure/pack.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='measure_sample'; File='tests/gpu/measure/sample.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='measure_ega'; File='tests/gpu/measure/ega.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='measure_pga'; File='tests/gpu/measure/pga.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
        @{ Name='measure_cga'; File='tests/gpu/measure/cga.slang'; Stage='compute'; Entry='main'; Variants=@('precise-column') }
    )
}
