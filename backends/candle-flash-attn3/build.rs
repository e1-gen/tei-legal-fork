use std::env;
use std::path::{Path, PathBuf};

fn require(path: &Path) {
    if !path.exists() {
        panic!("required FlashAttention-3 source is missing: {}", path.display());
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=FLASH_ATTN3_SRC");
    let root = PathBuf::from(
        env::var("FLASH_ATTN3_SRC")
            .expect("FLASH_ATTN3_SRC must point at the pinned Dao-AILab/flash-attention checkout"),
    );
    let hopper = root.join("hopper");
    let cutlass = root.join("csrc/cutlass/include");
    let wrapper = PathBuf::from("kernels/flash_attn3_candle.cu");
    let scheduler = hopper.join("flash_prepare_scheduler.cu");
    let fp16 = hopper.join("instantiations/flash_fwd_hdim64_fp16_sm90.cu");
    for path in [&wrapper, &scheduler, &fp16, &cutlass] {
        require(path);
    }

    println!("cargo:rerun-if-changed={}", wrapper.display());
    println!("cargo:rerun-if-changed={}", scheduler.display());
    println!("cargo:rerun-if-changed={}", fp16.display());

    let mut build = cc::Build::new();
    build
        .cuda(true)
        .cpp(true)
        .std("c++17")
        .opt_level(3)
        .include(&hopper)
        .include(&cutlass)
        .file(&wrapper)
        .file(&scheduler)
        .file(&fp16)
        .flag("-arch=sm_90a")
        // Candle CUDA kernels use per-thread default streams. A legacy-default
        // wrapper silently serializes the entire model even at 100% GPU load.
        .flag("--default-stream=per-thread")
        .flag("--expt-relaxed-constexpr")
        .flag("--expt-extended-lambda")
        .flag("--use_fast_math")
        .flag("-Xcompiler=-fPIC")
        .define("FLASHATTENTION_DISABLE_BACKWARD", None)
        .define("FLASHATTENTION_DISABLE_SPLIT", None)
        .define("FLASHATTENTION_DISABLE_PAGEDKV", None)
        .define("FLASHATTENTION_DISABLE_APPENDKV", None)
        .define("FLASHATTENTION_DISABLE_LOCAL", None)
        .define("FLASHATTENTION_DISABLE_SOFTCAP", None)
        .define("FLASHATTENTION_DISABLE_PACKGQA", None)
        .define("FLASHATTENTION_DISABLE_FP8", None)
        .define("FLASHATTENTION_DISABLE_SM80", None)
        .define("FLASHATTENTION_DISABLE_HDIM96", None)
        .define("FLASHATTENTION_DISABLE_HDIM128", None)
        .define("FLASHATTENTION_DISABLE_HDIM192", None)
        .define("FLASHATTENTION_DISABLE_HDIM256", None)
        .define("FLASHATTENTION_DISABLE_HDIMDIFF64", None)
        .define("FLASHATTENTION_DISABLE_HDIMDIFF192", None)
        .compile("candle_flash_attn3");

    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
