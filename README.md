
# NVIDIA PersonaPlex – AI Voice Assistant

An experimental AI-powered voice assistant exploring conversational speech generation, customizable AI personalities and voice interaction using NVIDIA PersonaPlex.

Built with React, TypeScript, Python, Gradio, PyTorch and Hugging Face Spaces.

**[View Application Interface](https://ai-chat-nvidia-powered.netlify.app/)**

> **Project Status:** Experimental. The frontend is deployed, but GPU-powered inference is currently inactive.

<!-- Application screenshot -->

## Project Overview

This project explores the integration of NVIDIA PersonaPlex, a conversational speech AI model, into a custom web application.

The application combines a modern React frontend with a Python-based AI backend hosted on Hugging Face Spaces.

The main objective is to experiment with speech-to-speech AI, customizable assistant personalities, voice selection and GPU-powered model inference.

## Key Features

- AI-powered voice interaction
- Microphone audio recording
- Audio input and output processing
- Speech-to-speech response generation
- Customizable AI personalities
- Multiple predefined AI voices
- Text and audio response output
- Browser audio recording compatibility
- Hugging Face model integration
- GPU-accelerated inference
- Custom React user interface
- Experimental Slovak-language assistant configuration

## Technology Stack

| Technology | Purpose |
|---|---|
| React | Frontend development |
| TypeScript | Type-safe application development |
| Vite | Development and production build tooling |
| JavaScript | Application logic |
| CSS | Custom user interface styling |
| Python | AI backend development |
| Gradio | AI model interface |
| PyTorch | Model loading and inference |
| NVIDIA PersonaPlex | Conversational speech generation |
| Hugging Face Spaces | AI backend infrastructure |
| CUDA | GPU-accelerated computation |
| SentencePiece | Text tokenization |
| Netlify | Frontend deployment |
| Git & GitHub | Version control |

## AI Model

The project integrates NVIDIA PersonaPlex 7B, an AI model designed for conversational speech interaction and voice and role control.

- [NVIDIA PersonaPlex Model](https://huggingface.co/nvidia/personaplex-7b-v1)
- [NVIDIA PersonaPlex Repository](https://github.com/NVIDIA/personaplex)

The experimental application processes recorded audio and generates speech responses with configurable voices and assistant personalities.

## Application Architecture

```text
React + TypeScript Frontend
          |
          v
AI Backend Integration
          |
          v
Hugging Face Spaces
          |
          v
Python + Gradio + PyTorch
          |
          v
NVIDIA PersonaPlex 7B
          |
          v
Generated Audio and Text
```

## Backend Features

- Hugging Face model weight downloading
- Lazy GPU model initialization
- Audio normalization and resampling
- Voice embedding integration
- Configurable persona prompts
- Model warmup and caching
- Audio token processing
- Speech response generation
- Text token decoding

## Project Structure

```text
ai-chat-nvidia-powered/
├── hf-space/
├── public/
├── src/
├── server.js
├── package.json
├── package-lock.json
├── vite.config.ts
├── tsconfig.json
├── eslint.config.js
├── index.html
└── README.md
```

## Local Frontend Development

Clone the repository:

```bash
git clone https://github.com/deboker/ai-chat-nvidia-powered.git
cd ai-chat-nvidia-powered
```

Install dependencies:

```bash
npm install
```

Start the frontend development server:

```bash
npm run dev
```

Create a production build:

```bash
npm run build
```

A compatible Node.js environment is required.

These commands start or build the frontend only. AI-powered voice generation requires a compatible and operational backend.

## Deployment

### Frontend

The frontend is deployed on Netlify.

- Build command: `npm run build`
- Publish directory: `dist`

### AI Backend

The Python backend is designed to run on Hugging Face Spaces with compatible GPU infrastructure.

The backend requires compatible versions of Python, PyTorch, Gradio and NVIDIA PersonaPlex dependencies.

## Security Considerations

Hugging Face access tokens and other sensitive credentials must be stored securely on the server side.

Do not commit API tokens or credentials to the repository.

Private access tokens must not be exposed through frontend environment variables, including variables prefixed with `VITE_`.

A secure server-side integration is required before production deployment.

## Development Focus

- Conversational AI experimentation
- Speech-to-speech AI integration
- Audio processing
- React and TypeScript development
- Python-based AI backend development
- GPU-powered model inference
- Hugging Face infrastructure
- AI model integration
- Frontend and backend communication
- Cloud deployment

## Project Status

This project is an experimental AI application and technical proof of concept.

The frontend remains publicly accessible for portfolio and demonstration purposes.

GPU inference is currently inactive to avoid unnecessary infrastructure costs. The backend also requires dependency updates to support the current Hugging Face ZeroGPU environment.

Full voice generation functionality is therefore temporarily unavailable.

## Future Improvements

- Update PyTorch and PersonaPlex dependencies
- Restore ZeroGPU compatibility
- Improve backend authentication
- Implement secure server-side API communication
- Improve audio streaming and response latency
- Improve browser compatibility
- Restore functional AI voice generation

## Developer

**Andrej Andrasik**

Frontend Developer | React | Next.js | TypeScript | WordPress | AI Integrations

- [Portfolio](https://portfolio-andrey-new.netlify.app/)
- [GitHub](https://github.com/deboker)
- [Application Interface](https://ai-chat-nvidia-powered.netlify.app/)
