# tela Volta

**Native MiniMax H3 video and stereo audio generation on NVIDIA Tesla V100 (Volta, SM70)**

[日本語](README.ja.md) · [Build and run on V100](docs/SM70.md) · [v0.1.0 release notes](RELEASE_NOTES.md) · [Upstream README](README.upstream.md)

Tela Volta is an independently developed fork of [sfumato-ai/tela](https://github.com/sfumato-ai/tela), designed around the computational and memory constraints of NVIDIA Volta GPUs.
It goes beyond porting CUDA kernels to SM70: it introduces a precision strategy, typed state and cache formats, stage-specific resource management, and a numerical validation framework, while retaining and extending the upstream H3 pipeline.
Development follows its own V100-focused priorities; it is not intended to track every upstream feature or replace upstream Tela on newer GPUs.
In **v0.1.0** and on `main`, you can generate an MP4 from text alone (T2VA) or
from text and one still image (Ref2VA). Both modes support LCM and `res_multistep`
through the CLI and the [public C ABI v5](native/include/tela/engine.h).
Generation runs in native C++20 and CUDA without a Python or PyTorch runtime.

## Design choices and differences from upstream

The H3 model architecture, conditioning and packing semantics, sampling algorithms, CLI and C ABI are derived from upstream Tela. The fork deliberately differs in how it represents numerical state, executes the model and manages resources. The following choices describe the released SM70 path, not a claim that it is universally better than upstream.

| Design choice | Rationale and benefit | Trade-off |
| --- | --- | --- |
| FP32 text and DiT state | Retains FP32 activations and residual state without repeatedly narrowing them to BF16/FP16 on Volta, which has no native BF16 Tensor Core support. | FP32 state takes twice the storage of BF16 for the same tensor shape. |
| W8A16 / W16A16 with dynamic-range scaling | Keeps INT8 or 16-bit stored weights, uses FP16 Tensor Core operands and FP32 accumulation, and scales operands to mitigate FP16 overflow and underflow. | Weight/activation preparation, scaling and numerical checks add work and temporary storage. |
| Stage-specific model and resource lifetime | Releases large encoder and decoder resources between phases, and keeps all 50 DiT blocks resident during ordinary denoising. The tested T2VA and Ref2VA workloads fit on a 32 GiB V100. | Limits overlap and prefetching; automatic offload is not available in ordinary generation, and larger workloads are not guaranteed to fit. |
| Typed Request and cache formats | Preserves FP32 text states across conditioning, saved requests and caching; distinguishes dtype, backend and weight generation when identifying cached encodings. | Changes internal types and serialization; newer FP32 requests are not guaranteed to be readable by upstream or older builds. |
| Shared pipeline, explicit backend boundaries | Shares request handling, packing, model layout, execution order and sampler control between SM70 and the upstream-derived Modern path, while selecting precision-specific implementations. | Requires changes to shared types and ownership contracts, rather than an isolated kernel replacement. Modern GPU generation remains unverified in this fork. |
| Independent FP64 reference checks and regression tests | Separates local arithmetic error from changes to full-model outputs, and makes numerical regressions measurable. | Increases development and test cost; local numerical agreement does not establish full-model equivalence or perceptual quality. |

The SM70 Dense Attention implementation uses adapted 1Cat-vLLM and CUTLASS code under pinned revisions; it is not presented as a new attention algorithm. See [third-party notices](THIRD_PARTY_NOTICES.txt).

For developers evaluating this fork or porting its ideas to other GPUs, see the [architecture and design rationale](docs/volta/ref2va/refactor-design.md) and [shared versus SM70-specific implementation inventory](docs/volta/ref2va/refactor-inventory.md). The V100 support table below describes the actual feature boundary.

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

| Feature | SM70 behavior |
| --- | --- |
| T2VA and single-image Ref2VA | Native Qwen3-VL Vision and LM, Video VAE encoder, video and stereo audio decoders |
| [Samplers](docs/SM70.md#samplers) | LCM by default or `res_multistep`. Use eight steps for LCM with an image |
| CLI and C ABI v5 | `tela render`, `libtela`, encoding cache, cancellation and retry. Saved Request replay returns the video latent |
| Generation settings | Dense attention, CFG 1, shift 12/3, `--spark off --reuse off`. Set `--cuda-graph off` for Ref2VA and for `res_multistep` |
| Memory | All 50 DiT blocks stay resident during denoising. Tail streaming is diagnostic only. Ordinary generation has no automatic offload |

SM70 does not support Spark-H3, INT4/W4A16, LoRA, I2V, FL2VA, multiple images,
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

## Numerical validation

The fork uses independent FP64 reference calculations for selected numerical operations, fixed-input regression tests and full-length render comparisons. This is intended to assess numerical behavior separately from subjective output quality.

For the v0.1.0 [final regression](docs/volta/ref2va/phase-3b.3-8d-report.md), 126 diagnostic files across four short test cases matched their established native baselines bit-for-bit. Five full-length renders matched all 705 RGB frames, decoded PCM and MP4 files against their respective native baselines. SM70 Release passed 13 CPU and 11 GPU tests.

These results establish reproducibility for the tested configurations, **not** numerical equivalence to all upstream or ComfyUI implementations. The Refiner and Block 49 strict checks, the Video VAE encoder comparison with ComfyUI, external Qwen Vision/LM compatibility criteria, and final listening review remain outstanding; official golden references are unavailable. See the [completion report](docs/volta/ref2va/completion-report.md) for the exact test scope and unresolved items.

## License and attribution

Original Tela © 2026 ScrapeGraphAI Inc. (Sfumato AI). See the [Business Source License 1.1](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.txt). Model weights have separate licenses.
