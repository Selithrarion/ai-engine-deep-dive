fn main() {
    // println!("cargo:rerun-if-changed=src/kernels/vec_add.hip");
    //
    // cc::Build::new()
    //     .file("src/kernels/vec_add.hip")
    //     .cpp(true)
    //     .compiler("hipcc")
    //     .flag("-O3")
    //     .compile("vec_add_kernel");

	prost_build::compile_protos(&["src/proto/onnx.proto3"], &["src/"]).unwrap();
}