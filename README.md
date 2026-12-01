# OminiX DS4F Cluster

DeepSeek V4.1 Flash inference on Apple silicon using the Rust MLX bindings,
Metal kernels and JACCL tensor parallelism. The server exposes
OpenAI-compatible completion endpoints.

See the [runtime build and launch guide](deepseek-v41-mlx/README.md). The
workspace includes the MLX C bridge used for named distributed groups and
the Rust bindings from OminiX-MLX. Model weights and compiled MLX artifacts
are separate dependencies. The tested cluster used four M5 Ultra Macs with
the model sharded across all four.

The source is based on the DeepSeek runtime from OminiX-MLX. See the
[third-party notices](deepseek-v41-mlx/THIRD_PARTY_NOTICES.md) and the
licenses in this repository.
