fn main() {
    println!("cargo:rerun-if-changed=kernels/fp8_linear.cu");
    println!("cargo:rerun-if-changed=kernels/cutlass_fp8_linear.cu");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=cudart");

    cc::Build::new()
        .cuda(true)
        .cudart("shared")
        .flag("-O3")
        .flag("--use_fast_math")
        .flag("--generate-code=arch=compute_90,code=sm_90")
        .flag("--default-stream=per-thread")
        .file("kernels/fp8_linear.cu")
        .compile("candle_fp8_linear");

    if let Ok(cutlass_root) = std::env::var("CUTLASS_ROOT") {
        cc::Build::new()
            .cuda(true)
            .cudart("shared")
            .include(format!("{cutlass_root}/include"))
            .include(format!("{cutlass_root}/tools/util/include"))
            .flag("-O3")
            .flag("--use_fast_math")
            .flag("--expt-relaxed-constexpr")
            .flag("--expt-extended-lambda")
            .flag("--generate-code=arch=compute_90a,code=sm_90a")
            .flag("--default-stream=per-thread")
            .file("kernels/cutlass_fp8_linear.cu")
            .compile("candle_cutlass_fp8_linear");
        println!("cargo:rustc-cfg=has_cutlass_fp8");
    }
}
