# Building and Evaluating a Stable Diffusion Image Generation API

## Abstract
This thesis presents the design, implementation, and evaluation of a practical text-to-image generation system built with Stable Diffusion and exposed through a REST API. The project uses the `runwayml/stable-diffusion-v1-5` model through the Hugging Face Diffusers library, with runtime adaptation for both CPU and GPU environments. A FastAPI service is implemented to support prompt-based image generation and health monitoring, enabling external clients such as Postman to test and consume the system.

The work focuses on transforming a local script into a reusable service architecture, introducing configurable inference parameters (`num_inference_steps` and `guidance_scale`) for quality-performance tradeoffs. During evaluation, a black-image failure mode was observed and resolved by adjusting safety-checker behavior in the local inference pipeline. The resulting system reliably returns PNG outputs from JSON requests and demonstrates a reproducible workflow for rapid experimentation.

This thesis contributes a lightweight but production-oriented blueprint for deploying diffusion models as web services, discusses engineering tradeoffs, and provides a methodology for technical validation under constrained local resources.

## 1. Introduction
Recent advances in generative AI have enabled high-quality image synthesis from natural language prompts. Diffusion models, especially latent diffusion variants such as Stable Diffusion, have become widely adopted due to their strong quality, open model availability, and flexibility in deployment.

However, many implementations remain script-centric and difficult to integrate into larger applications. This project addresses that gap by developing a service-based architecture where text prompts are submitted via HTTP and images are returned as binary responses. The objective is to make image generation testable, modular, and easy to integrate into downstream tools.

### 1.1 Problem Statement
A standalone script can generate images, but it is not ideal for:
- external client testing,
- parameterized requests,
- service-level reliability checks,
- integration with frontend or automation pipelines.

### 1.2 Objectives
The primary objectives are:
- Convert script-based Stable Diffusion inference into an API-driven service.
- Support prompt-driven generation with configurable inference settings.
- Ensure compatibility with local CPU/GPU environments.
- Validate behavior through HTTP testing (Postman-compatible workflow).
- Diagnose and resolve common output issues (e.g., black images).

## 2. Background
### 2.1 Diffusion Models
Diffusion models synthesize images through iterative denoising. Starting from random latent noise, a learned denoiser progressively reconstructs an image that aligns with a text condition. In latent diffusion, this process operates in compressed latent space, reducing compute requirements while preserving quality.

### 2.2 Stable Diffusion v1.5
`runwayml/stable-diffusion-v1-5` is a widely used checkpoint balancing quality and inference speed. It supports prompt-conditioned generation and can be run locally with the Diffusers ecosystem.

### 2.3 Service-Oriented Inference
Serving models through APIs improves interoperability. Clients can send JSON payloads, receive generated media, and include inference controls without modifying model code.

## 3. System Design and Implementation
### 3.1 Architecture Overview
The system follows a single-service design:
- Model Layer: Stable Diffusion Pipeline (`diffusers`).
- Runtime Layer: PyTorch device management (`cpu`/`cuda`).
- API Layer: FastAPI endpoints for health and generation.
- Client Layer: Postman/HTTP clients.

### 3.2 Core Components
1. Model initialization
- Loads Stable Diffusion v1.5 via `StableDiffusionPipeline.from_pretrained`.
- Chooses `torch.float16` on CUDA, `torch.float32` on CPU.

2. Device adaptation
- Automatically routes inference to GPU when available.
- Enables attention slicing on CUDA to reduce VRAM pressure.

3. API endpoints
- `GET /health`: verifies service readiness and active device.
- `POST /generate`: accepts JSON request with prompt and parameters.

4. Response handling
- Generated image is encoded as PNG in memory (`BytesIO`).
- Returned as `StreamingResponse` (`image/png`).

### 3.3 Request Schema
The generation request includes:
- `prompt` (string, required)
- `num_inference_steps` (int, default 20, range 1-100)
- `guidance_scale` (float, default 7.5, range 1.0-20.0)

Input validation is enforced to prevent invalid calls and improve API robustness.

## 4. Methodology
This section defines the research and engineering methodology used to build and evaluate the system.

### 4.1 Methodological Approach
A design-science and iterative prototyping methodology was applied:
- Phase 1: Baseline script verification.
- Phase 2: API transformation.
- Phase 3: Endpoint-level testing.
- Phase 4: Failure diagnosis and remediation.
- Phase 5: Performance-quality tuning and documentation.

### 4.2 Experimental Setup
- Platform: Windows local development environment.
- Language: Python 3.13.
- Frameworks/Libraries:
  - FastAPI
  - Uvicorn
  - Diffusers
  - PyTorch
  - Transformers/Accelerate/Safetensors
- Model: `runwayml/stable-diffusion-v1-5`.
- Client Test Tool: Postman-compatible HTTP requests.

### 4.3 Procedure
1. Convert script to API:
- Replace hard-coded prompt flow with REST endpoint.
- Add health endpoint for liveness checks.

2. Parameterize generation:
- Introduce request-time controls (`num_inference_steps`, `guidance_scale`).
- Add range validation constraints.

3. Validate endpoint behavior:
- Send JSON requests via HTTP and save returned PNG.
- Check response type and binary integrity.

4. Diagnose black-image issue:
- Observe unexpectedly dark/black outputs under local settings.
- Investigate pipeline behavior and safety filtering path.
- Apply and retest mitigation by disabling local safety replacement.

5. Re-evaluate output:
- Generate with moderate step count and compare output characteristics.
- Verify image byte size and PNG signature.

### 4.4 Evaluation Criteria
The system was evaluated using practical engineering criteria:
- Functional correctness: endpoints return expected payloads/status.
- Output validity: generated file is a valid PNG and non-empty.
- Configurability: request parameters alter inference behavior.
- Stability: repeated requests do not crash service.
- Debuggability: failure causes are traceable and fixable.

### 4.5 Reproducibility
The methodology is reproducible by:
- using explicit dependency installation,
- fixed model ID,
- deterministic endpoint contracts,
- documented request examples.

## 5. Results and Discussion
### 5.1 Functional Results
- Health endpoint returned structured status JSON.
- Generate endpoint successfully returned PNG bytes.
- Client-side output was persisted as image files for inspection.

### 5.2 Black-Image Failure and Resolution
A black-image issue emerged during testing. The practical remediation used in this local setup was to disable safety-checker replacement behavior, after which generated outputs returned expected visual content. This highlights that deployment defaults may require environment-specific tuning.

### 5.3 Quality vs Performance Tradeoff
- Lower `num_inference_steps` improves latency but may reduce detail.
- Higher steps increase visual coherence at higher compute cost.
- `guidance_scale` affects prompt adherence versus diversity.

In constrained environments (CPU), low-to-mid step counts provide a workable balance for API testing.

## 6. Limitations
The current implementation has the following limitations:
- Single-model support (no dynamic model routing).
- No authentication, rate limiting, or request queue.
- No persistent metadata storage for prompts/results.
- Limited observability (no metrics/tracing stack).
- Safety behavior adjusted for local testing, requiring policy review for public deployment.

## 7. Ethical and Safety Considerations
Generative systems can produce sensitive, misleading, or unsafe outputs if unconstrained. For real-world deployment, governance controls should include:
- content policy enforcement,
- audit logging,
- user access controls,
- abuse monitoring,
- clear disclosure that outputs are AI-generated.

Any relaxation of safety filters for debugging should be treated as a controlled development configuration, not a default production setting.

## 8. Conclusion
This thesis demonstrated how a local Stable Diffusion script can be transformed into a configurable API service suitable for integration and testing workflows. The implementation achieved reliable HTTP-based image generation, exposed controllable inference parameters, and resolved a key output issue through iterative diagnostics. The project confirms that even a lightweight architecture can provide substantial utility when designed with clear interfaces, validation, and reproducible testing methodology.

## 9. Future Work
Potential extensions include:
- asynchronous job handling for long-running generations,
- model selection endpoint and checkpoint management,
- image size and seed controls,
- prompt history database,
- containerized deployment,
- API authentication and usage quotas,
- automated benchmark suite (latency, throughput, visual quality metrics).

## References
- Rombach, R., Blattmann, A., Lorenz, D., Esser, P., & Ommer, B. (2022). High-Resolution Image Synthesis with Latent Diffusion Models.
- Hugging Face Diffusers Documentation.
- FastAPI Documentation.
- PyTorch Documentation.
