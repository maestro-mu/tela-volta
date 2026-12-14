[日本語 README](https://github.com/maestro-mu/tela-volta/blob/v0.1.0/README.ja.md) · [Build and run on V100](https://github.com/maestro-mu/tela-volta/blob/v0.1.0/docs/SM70.md) · [Completion report](https://github.com/maestro-mu/tela-volta/blob/v0.1.0/docs/volta/ref2va/completion-report.md)

Tela Volta v0.1.0 generates MiniMax H3 video and stereo audio on NVIDIA Tesla V100.
Download the **Source code** ZIP or tar.gz and build the SM70 version from source.
This release includes no prebuilt binaries, model checkpoints or generated media.

## Highlights

- Generate an MP4 from a text prompt (T2VA) or guide the whole clip with one still image (Ref2VA).
- Run Qwen3-VL Vision and LM, Video VAE encoding, denoising and both decoders in native C++20 and CUDA. Generation requires no Python or PyTorch runtime.
- Choose LCM or `res_multistep` in the CLI or public C ABI v5. Reuse the encoding cache, cancel and retry renders, or replay a saved Request for video latent diagnostics.
- Volta and Modern share the H3 pipeline, model loader, weight residency and denoising control. A unified CMake build selects the SM70 backend explicitly.

## Performance

The [Phase 8D CLI measurements](https://github.com/maestro-mu/tela-volta/blob/v0.1.0/docs/volta/ref2va/evidence/phase-3b.3-8d/performance.json) show **about 7 min 30 s** to generate a 5.875-second clip at 640 × 1152 (about 0.74 MP), 141 frames and 24 fps.

The test used a Tesla V100 PCIe 32 GiB, CUDA 12.9, Eros-Max INT8, Qwen3-VL INT8, FP16 Video VAE and FP32 Audio VAE. All runs used eight steps, CFG 1, shift 12/3, dense attention and CUDA Graph off.

| Mode | Sampler | Process wall time | Peak process VRAM |
| --- | --- | ---: | ---: |
| T2VA | LCM | 449.833 s | 27,454 MiB |
| Ref2VA | LCM | 453.008 s | 27,494 MiB |
| Ref2VA | `res_multistep` | 453.307 s | 27,494 MiB |

Ref2VA times are the mean of two runs per sampler. T2VA ran once. Ref2VA peaked at about 26.85 GiB of process VRAM. These results apply only to the measured inputs, models, resolution and clip length.

## Validation

[Phase 8D](https://github.com/maestro-mu/tela-volta/blob/v0.1.0/docs/volta/ref2va/phase-3b.3-8d-report.md) tested the [approved product code](https://github.com/maestro-mu/tela-volta/commit/855a8e992c907f2329560e6a34036cf938c6c580) against established native baselines.

- Verified 740 DiT weight tensors and 900 Qwen LM weight tensors.
- Matched 126 diagnostic files bit-for-bit across four short clips covering both input modes and samplers.
- Matched all 705 RGB frames, decoded PCM and MP4 files across five full-length renders. T2VA with `res_multistep` was tested only at short length.
- Built and linked SM70 and SM86 in Release and Debug on Linux. SM70 Release passed 13 CPU and 11 GPU tests. SM86 passed 25 selected CPU tests in each configuration. Generation on Modern GPUs remains unverified.
- Preserved C ABI v5 and all 21 exports. The installed CLI and C API reproduced the short Ref2VA LCM baseline on V100.

## Build requirements

Use a separate SM70-only directory with `-DCMAKE_CUDA_ARCHITECTURES=70`. CUDA 12.x is required. CUDA 12.9 with GCC 14 is the recommended, tested Linux toolchain. Use CMake 3.28+, Ninja or Make, Git, FFmpeg and ffprobe.

Follow the [SM70 guide](https://github.com/maestro-mu/tela-volta/blob/v0.1.0/docs/SM70.md#build) for the pinned clean 1Cat-vLLM and CUTLASS checkouts and [compatible model files](https://github.com/maestro-mu/tela-volta/blob/v0.1.0/docs/SM70.md#model-files). The upstream installers fetch sfumato-ai/tela binaries. The fork tag is `v0.1.0`. The CLI retains the upstream version string `0.5.19` and ABI v5.

## Known limitations

- SM70 uses dense attention, CFG 1 and shift 12/3. Ref2VA and `res_multistep` require INT8 DiT and text with CUDA Graph off. Ref2VA with LCM requires eight steps.
- All 50 DiT blocks stay resident during ordinary denoising. Tail streaming is diagnostic only. Automatic offload, Spark-H3, W4A16, LoRA, FL2VA, multiple images and video or audio references are unsupported.
- CUDA 13 cannot compile SM70. Mixed SM70/Modern builds are unsupported. Windows hardware and full-pipeline sanitizer coverage remain unverified. SM86 retains five existing hot spills.
- The Refiner strict check and Block 49 raw, row and LSE checks still fail their original thresholds. The Video VAE encoder comparison with ComfyUI measured relative L2 of 0.00264715 against a limit of 0.002. Qwen Vision/LM external compatibility criteria remain unset. Official golden references are unavailable for this validation.
- Final listening review is pending. The native regression results establish reproducibility for the tested inputs.

## Attribution and license

Tela Volta is an independent fork of [sfumato-ai/tela](https://github.com/sfumato-ai/tela). Original Tela © 2026 ScrapeGraphAI Inc. (Sfumato AI).
See the [Business Source License 1.1 (BUSL-1.1)](https://github.com/maestro-mu/tela-volta/blob/v0.1.0/LICENSE) and [third-party licenses and notices](https://github.com/maestro-mu/tela-volta/blob/v0.1.0/THIRD_PARTY_NOTICES.txt). The SM70 installation includes the 1Cat and CUTLASS BSD-3-Clause license texts. Model weights have separate licenses.
