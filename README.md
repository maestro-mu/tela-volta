# Tela Volta

**Native MiniMax H3 video and audio generation on NVIDIA Tesla V100 (Volta, SM70)**

[日本語](README.ja.md) · [Build and run on V100](docs/SM70.md) · [Upstream README](README.upstream.md)

Tela Volta is an independent fork of [sfumato-ai/tela](https://github.com/sfumato-ai/tela).
The V100 build takes a text prompt and an optional still image and produces an MP4 with stereo audio.
The text, vision and video encoders, denoiser and both decoders run in C++20 and CUDA without a Python or PyTorch runtime.

## Run your first clip

1. Use a V100 with 32 GB of memory. The tested Linux build uses CUDA 12.9, GCC 14, CMake 3.28+ and Ninja. Install FFmpeg and ffprobe for media output.
2. Follow the [SM70 build instructions](docs/SM70.md#build) to check out the pinned 1Cat-vLLM and CUTLASS sources. Set `FMHA_ROOT` and `CUTLASS_ROOT` to their absolute paths. Build separately with `CMAKE_CUDA_ARCHITECTURES=70`. CUDA 13 cannot compile this target.
3. Supply the Eros INT8 checkpoint, Qwen3-VL text encoder and video/audio VAEs listed in the [smoke render](docs/SM70.md#reproducible-smoke-render). Run the command there from the repository root. It generates `native-t2va.mp4` from the toy-boat prompt.

## Build and install

Both GPU builds use the same CMake targets. Use a separate build directory
for each. On V100, select SM70 only and supply both [pinned dependencies](docs/SM70.md#build).
Modern builds default to SM86, SM89 and SM120 and need neither external checkout.

| Target | Output or purpose |
| --- | --- |
| `tela-cli` | The `tela` executable with the static engine |
| `tela` | The shared library with C ABI v5. Request `libtela.so` with Linux Ninja |
| `tela_engine` | The static engine for in-tree clients |
| `tela_w4a4` | Standalone library included in the Modern installation only |

Install the [complete prefix](docs/SM70.md#build) so the executable can locate
the tokenizer, presets and notices. See [tests](docs/SM70.md#testing) for the
CPU suites, GPU checks and diagnostics that require model files.

## V100 support

| Feature | Status |
| --- | --- |
| Text to video and audio (T2VA) | Tested with Eros INT8, dense attention, CFG 1 and both LCM and `res_multistep` |
| CLI and C API | `tela render` and `libtela` with the `tela_*` API |
| [Single-image Ref2VA](docs/SM70.md#single-image-ref2va) | CLI and C ABI v5 on `feature/volta-ref2va`. Eros INT8, LCM8 or `res_multistep`, CFG1, CUDA Graph off. [Validation and pending listening review](docs/volta/ref2va/completion-report.md) |
| Multiple images, video or audio references, first/last-frame conditioning | Unsupported on SM70 |
| I2V, FL2VA, LoRA, Spark, INT4 and partial residency | Unsupported in the SM70 build |
| SeedVR2, RelayVSR, quantization export, RefMod build and Codec gazer | Unavailable on SM70 |

LCM remains the default. To try `res_multistep`, change the [eight-step command](docs/SM70.md#single-image-ref2va) to `--sampler res_multistep` and keep the same knots and `--cuda-graph off`. The sampler reuses the previous video and audio prediction and draws no extra step noise. [Sampler options and C API](docs/SM70.md#samplers).

Use `--spark off --reuse off`. All 50 DiT blocks stay resident during denoising. See the [complete limits](docs/SM70.md#supported-operation) before using examples from the upstream project.

## Performance baseline

The [Phase 3B.2 run](https://github.com/maestro-mu/tela/commit/38a2566ca4577f383fe3019eaaa85592d1e5df2f) on a V100 32 GB took **450.66 s** for 640 × 1152, 141 frames and eight steps with a warm OS cache. Denoising took 413.82 s, text encoding 2.70 s and video/audio decoding 31.97 s. These figures describe the archived build at `38a2566`. The native T2VA base for this branch is `6b3d916`.

## License and attribution

Original Tela © 2026 ScrapeGraphAI Inc. (Sfumato AI). See the [Business Source License 1.1](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.txt). Model weights have separate licenses.
