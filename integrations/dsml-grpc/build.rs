fn main() -> Result<(), Box<dyn std::error::Error>> {
    // A vendored protoc: no system protobuf compiler needed.
    std::env::set_var("PROTOC", protoc_bin_vendored::protoc_bin_path()?);
    tonic_build::compile_protos("proto/dsml.proto")?;
    println!("cargo:rerun-if-changed=proto/dsml.proto");
    Ok(())
}
