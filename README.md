# Tela Volta

**Native MiniMax H3 video and stereo audio generation on NVIDIA Tesla V100 (Volta, SM70)**

[日本語](README.ja.md) · [Build and run on V100](docs/SM70.md) · [v0.1.0 release notes](RELEASE_NOTES.md) · [Upstream README](README.upstream.md)

Tela Volta is an independent fork of [sfumato-ai/tela](https://github.com/sfumato-ai/tela).
In **v0.1.0** and on `main`, you can generate an MP4 from text alone (T2VA) or
from text and one still image (Ref2VA). Both modes support LCM and `res_multistep`
through the CLI and the [public C ABI v5](native/include/tela/engine.h).
Generation runs in native C++20 and CUDA without a Python or PyTorch runtime.

## Run your first clip

1. Use a Tesla V100 with 32 GiB of memory. The tested Linux toolchain uses CUDA 12.9, GCC 14 and CMake 3.28+. Install Ninja or Make, FFmpeg and ffprobe.
2. Follow the [SM70 build instructions](docs/SM70.md#build) to obtain the pinned 1Cat-vLLM and CUTLASS sources. Use a separate build directory with `CMAKE_CUDA_ARCHITECTURES=70`. SM70 requires CUDA 12.x. CUDA 13 and mixed SM70/Modern builds are unsupported.
3. Supply the Eros-Max INT8 checkpoint, Qwen3-VL INT8 encoder and video/audio VAEs listed under [model files](docs/SM70.md#model-files). Run the [T2VA example](docs/SM70.md#reproducible-smoke-render) from the repository root to generate `native-t2va.mp4` from the toy-boat prompt.
4. To guide the clip with an image, follow the [Ref2VA example](docs/SM70.md#single-image-ref2va). The image guides the whole scene. It does not fix the first frame.

## Build and install

This is a **source release**. Build from the `maestro-mu/tela-volta` tag `v0.1.0`.
The upstream `install.sh` and `install.ps1` fetch sfumato-ai/tela binaries.
The CLI retains the upstream version string `0.5.19` and ABI v5.

Volta and Modern use the same CMake targets in separate build directories.
Modern builds default to SM86, SM89 and SM120 and need neither external checkout.

| Target | Output or purpose |
| --- | --- |
| `tela-cli` | The `tela` executable with the static engine |
| `tela` | The shared library with C ABI v5. Request `libtela.so` with Linux Ninja |
| `tela_engine` | The static engine for in-tree clients |
| `tela_w4a4` | Standalone library included in the Modern installation only |

With Linux Ninja, build both SM70 products with `cmake --build build-sm70 --parallel 4 --target tela-cli libtela.so`.
Keep the [complete installation](docs/SM70.md#build) together so the executable can find the tokenizer, presets and notices.
See [testing](docs/SM70.md#testing) for CPU suites, GPU checks and diagnostics that require model files.

## V100 support

On this development branch, `-o clip.safetensors` saves [video and audio latents](docs/SM70.md#av-latent-output) and skips decoding by default.
If an eligible Spark request exceeds 31,744 packed rows, the engine warns once and uses Dense for that request.

| Feature | SM70 behavior |
| --- | --- |
| T2VA and single-image Ref2VA | Native Qwen3-VL Vision and LM, Video VAE encoder, video and stereo audio decoders |
| [Samplers](docs/SM70.md#samplers) | LCM by default or `res_multistep`. Set `--steps N` or `--knots`; eight steps are the Eros-Max comparison baseline |
| CLI and C ABI v5 | `tela render`, `libtela`, encoding cache, cancellation and retry. Saved Request replay returns AV latents on this branch |
| Generation settings | Dense attention by default, CFG 1, shift 12/3, `--spark off --reuse off`. Set `--cuda-graph off` for Ref2VA and for `res_multistep` |
| [Experimental Spark attention](docs/SM70.md#experimental-spark-attention) | `--spark on --cuda-graph off --reuse off`. Local numerical checks and short smoke tests only. Full-length quality evaluation is pending |
| Memory | All 50 DiT blocks stay resident during denoising. Tail streaming is diagnostic only. Ordinary generation has no automatic offload |

The development build accepts experimental W4A16 with a matching packed H3 checkpoint and `--quant dit=w4a16`.
SM70 does not support LoRA, I2V, FL2VA, multiple images,
video or audio references, or first/last-frame conditioning. See the [full limits](docs/SM70.md#supported-operation)
before using upstream examples.

## V100 performance

The [Phase 8D measurements](docs/volta/ref2va/evidence/phase-3b.3-8d/performance.json)
show **about 7 min 30 s** to generate a 5.875-second clip at 640 × 1152
(about 0.74 MP), 141 frames and 24 fps. The CLI ran on a Tesla V100 PCIe 32 GiB
with CUDA 12.9, Eros-Max INT8, Qwen3-VL INT8, FP16 Video VAE and FP32 Audio VAE.
All runs used eight steps, CFG 1, shift 12/3, dense attention and CUDA Graph off.

| Mode | Sampler | Process wall time | Peak process VRAM |
| --- | --- | ---: | ---: |
| T2VA | LCM | 449.833 s | 27,454 MiB |
| Ref2VA | LCM | 453.008 s | 27,494 MiB |
| Ref2VA | `res_multistep` | 453.307 s | 27,494 MiB |

Each Ref2VA time is the mean of two runs. T2VA ran once. Peak Ref2VA process VRAM was about 26.85 GiB.
These figures apply only to the measured inputs, models, resolution and clip length.
T2VA with `res_multistep` was checked on a short clip only.
See the [completion report](docs/volta/ref2va/completion-report.md) for regression coverage, outstanding numerical comparisons and the pending listening review.

## License and attribution

Original Tela © 2026 ScrapeGraphAI Inc. (Sfumato AI). See the [Business Source License 1.1](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.txt). Model weights have separate licenses.
