# Meetily NPU

**Meetily NPU is an unofficial fork of [Meetily](https://github.com/Zackriya-Solutions/meetily),
the open-source, privacy-first meeting assistant, rebuilt for Windows laptops with an NPU.**
It is not affiliated with or endorsed by Zackriya Solutions; all credit for Meetily goes to them.

### What is this?

Most new Windows laptops have an **NPU** (neural processing unit): a chip built for AI work
that uses far less power than the CPU. These are Intel Core Ultra, Snapdragon X and AMD Ryzen
AI laptops ("AI PCs" / Copilot+ PCs). Stock Meetily ignores it and transcribes on the CPU. On
a laptop that keeps several cores busy for the whole call, so the fans spin up, the battery
drains and everything else slows down.

This fork moves the heavy AI work onto the NPU:

- live transcription
- speaker identification
- meeting summaries

The CPU stays almost idle. Everything still runs **on your laptop**: no audio, transcript or
summary leaves it.

It also adds:

- hold-to-dictate in any app
- automatic detection of Zoom, Teams, Meet, Webex and Slack calls
- optional screen recording
- a checklist of action items with a follow-up email
- naming speakers, with voices remembered
- "Ask your meetings": questions about past meetings, answered with sources

### How much faster?

Measured on real laptops with the same 7-minute meeting. "Realtime" means how many times
faster than the audio plays.

| Task | Normal Meetily (CPU) | Meetily NPU | Difference |
|---|---|---|---|
| **Live transcription**, Intel Core Ultra 9 | 2.6× realtime, **2,052 CPU-seconds** | 45–53× realtime, **2.2–2.6 CPU-seconds** | ~18× faster, ~800× less CPU work |
| **Live transcription**, Snapdragon X Elite | 27× realtime, 46 CPU-seconds | 23.5× realtime, **1.95 CPU-seconds** | Same speed, ~24× less CPU work |
| **Importing a recording**, Snapdragon X Elite | 25× realtime | 65× realtime | ~2.6× faster |
| **Speaker identification**, per speech segment (Intel) | 267 ms | 4.9 ms | ~55× faster |
| **Meeting summary**, Intel Core Ultra 9 | 11–22 s | ~8 s, using ~2 CPU-seconds | 1.5–2.5× faster, CPU stays free |

- **Accuracy:** unchanged. The word error rate on 200 test recordings was 1.67% on the NPU and
  1.63–1.70% on the CPU.
- **Where the gain shows:** live transcription can't go faster than people speak, so the gain
  mostly appears as a quiet, cool laptop, not a faster transcript.
- **Memory:** the NPU uses the laptop's normal RAM, so it saves CPU and battery rather than
  memory.

| Laptop | Status |
|---|---|
| Intel Core Ultra (2024+) | ✅ Tested |
| Snapdragon X / X Elite | ✅ Tested on X Elite; ARM64 build |
| Snapdragon X2 | Should work, not tested |
| AMD Ryzen AI 300 / Max | ⚠️ **Experimental, never tested on AMD hardware**; see [below](#amd-ryzen-ai-experimental-untested) |
| Anything else | Works on the CPU, as in normal Meetily |

**Download:** [Releases](https://github.com/Yalkowni/meetily-npu/releases) ·
**Details and test methods:** [About this fork](#about-this-fork-npu-acceleration-and-extras-windows) ·
Automatic updates are switched off in this fork: new versions appear on the Releases page.

---

<div align="center" style="border-bottom: none">
    <h1>
        <img src="docs/Meetily-6.png" style="border-radius: 10px;" />
        <br>
        Privacy-First AI Meeting Assistant
    </h1>
    <a href="https://trendshift.io/repositories/21958" target="_blank"><img src="https://trendshift.io/api/badge/repositories/21958" alt="Zackriya-Solutions%2Fmeetily | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
    <br>
    <br>
    <a href="https://github.com/Zackriya-Solutions/meetily/releases/"><img src="https://img.shields.io/badge/Pre_Release-Link-brightgreen" alt="Pre-Release"></a>
    <a href="https://github.com/Zackriya-Solutions/meetily/releases"><img alt="GitHub Repo stars" src="https://img.shields.io/github/stars/Zackriya-Solutions/meetily?style=flat">
</a>
 <a href="https://github.com/Zackriya-Solutions/meetily/releases"> <img alt="GitHub Downloads (all assets, all releases)" src="https://img.shields.io/github/downloads/Zackriya-Solutions/meetily/total?style=plastic"> </a>
    <a href="https://github.com/Zackriya-Solutions/meetily/releases"><img src="https://img.shields.io/badge/License-MIT-blue" alt="License"></a>
    <a href="https://github.com/Zackriya-Solutions/meetily/releases"><img src="https://img.shields.io/badge/Supported_OS-macOS,_Windows-white" alt="Supported OS"></a>
    <a href="https://github.com/Zackriya-Solutions/meetily/releases"><img alt="GitHub Tag" src="https://img.shields.io/github/v/tag/Zackriya-Solutions/meetily?include_prereleases&color=yellow">
</a>
    <br>
    <h3>
    <br>
    Open Source • Privacy-First • Enterprise-Ready
    </h3>
    <p align="center">
    Get latest <a href="https://www.zackriya.com/meetily-subscribe/"><b>Product updates</b></a> <br><br>
    <a href="https://meetily.ai"><b>Website</b></a> •
    <a href="https://www.linkedin.com/company/106363062/"><b>LinkedIn</b></a> •
    <a href="https://discord.gg/crRymMQBFH"><b>Meetily Discord</b></a> •
    <a href="https://discord.com/invite/vCFJvN4BwJ"><b>Privacy-First AI</b></a> •
    <a href="https://www.reddit.com/r/meetily/"><b>Reddit</b></a>
</p>
    <p align="center">

A privacy-first AI meeting assistant that captures, transcribes, and summarizes meetings entirely on your infrastructure. Built by expert AI engineers passionate about data sovereignty and open source solutions. Perfect for enterprises that need advanced meeting intelligence without compromising on privacy, compliance, or control.

</p>

<p align="center">
    <img src="docs/meetily_demo.gif" width="650" alt="Meetily Demo" />
    <br>
    <a href="https://youtu.be/6FnhSC_eSz8">View full Demo Video</a>
</p>

</div>

---

> **Meetily PRO Upgrade Offer** - Meetily PRO is available for users who need speaker identification, API, MCP and other integrations, advanced exports, custom summary workflows, and team-ready features. Use coupon code **LAUNCH20** for **20% off** until the next Meetily Community Edition release. Pro adds speaker identification (who said what), custom summary templates, PDF/DOCX export, and MCP, CLI and webhook integrations. [Explore Meetily PRO →](https://meetily.ai/pro/)

---

<details>
<summary>Table of Contents</summary>

- [Introduction](#introduction)
- [Why Meetily?](#why-meetily)
- [Features](#features)
- [Installation](#installation)
- [Key Features in Action](#key-features-in-action)
- [System Architecture](#system-architecture)
- [For Developers](#for-developers)
- [Meetily PRO](#meetily-pro)
- [Contributing](#contributing)
- [License](#license)

</details>

## About this fork: NPU acceleration and extras (Windows)

This fork runs Meetily's speech recognition on the laptop's **NPU** and adds a few features
for Windows. Everything stays on the device, as in upstream Meetily.

**Why.** On a Core Ultra 9 laptop, stock Meetily used 2,052 CPU-seconds to live-transcribe a
7-minute meeting. That is about five cores busy for the whole call: loud fans, a draining
battery and a sluggish PC. Modern laptops have an NPU built for exactly this kind of steady,
low-power work.

**What we found** (details and every number in [docs/NPU_ACCELERATION.md](docs/NPU_ACCELERATION.md)):

| 7.2-min meeting, live | Speed | CPU time | Word error rate |
|---|---|---|---|
| Stock (CPU, int8) | 2.6× realtime | 2,052 CPU-s | 3.19% |
| This fork, Intel NPU | 45–53× realtime | 2.2–2.6 CPU-s | 2.06% |

- **Same accuracy.** On 200 LibriSpeech utterances: NPU 1.67%, CPU FP32 1.70%, CPU int8
  1.63% word error rate.
- **Snapdragon X Elite.** The Hexagon NPU encodes a 30 s window in 250 ms (CPU: 6.1 s), with
  an identical transcript.
- **AMD Ryzen AI: experimental and untested.** See [AMD Ryzen AI (experimental)](#amd-ryzen-ai-experimental-untested) below.
- **Dead ends.** Short or stitched windows lost words; the int8 model doesn't compile for
  the NPU. That's why the design uses one padded 30 s window with an FP16 encoder.

**What it adds:**

| Feature | Where | Notes |
|---|---|---|
| Parakeet on the NPU | Settings → Transcription | Auto (NPU → GPU → CPU) / NPU / CPU, shows where it runs and why it fell back |
| Speaker identification | Settings → Transcription | "Speaker 1, 2, …" labels; voice model on the NPU (4.9 ms vs 267 ms per segment on CPU); 87.5–100% on test meetings |
| Hold-to-dictate | Settings → Dictation | Hold the Copilot key (or another key) anywhere, speak, release: text is pasted where the cursor is, ~250 ms after release |
| Meeting detection | Settings → Recordings | Notices Zoom/Teams/Meet/Webex/Slack calls by microphone use; asks to record, or records automatically and stops when the call ends |
| Screen recording | Settings → Recordings | Optional screen video, GPU-encoded (Quick Sync), merged with the meeting audio |
| Summaries on the NPU | Settings → Summary → built-in AI | "Qwen3 1.7B on NPU": a 7-minute meeting summarized in ~8 s using ~2 CPU-seconds; GPU/CPU fallback |
| Speaker names | Click a speaker label in a transcript | Rename "Speaker 2" to a name; optionally remember the voice so future recordings label that person automatically (voiceprints stay on the device) |
| Action items | A meeting's Summary tab | Checklist from the summary's action items, with owners and deadlines; copy as a checklist or as a follow-up email |
| Ask your meetings | Sidebar → Ask your meetings | Ask in any language; local semantic search over all transcripts and summaries, answered by your summary model with numbered sources |

**How it was tested:** [docs/FORK_FEATURES.md](docs/FORK_FEATURES.md) has the test method and
results for each feature. Non-Windows builds and the stock CPU path are unchanged.

### AMD Ryzen AI (experimental, untested)

> **⚠️ Not tested on AMD hardware.** This support was written without access to a Ryzen AI
> laptop. It follows AMD's own published recipe for this speech model, and every step that
> could be checked on an Intel PC was, but it has **never run on a real AMD NPU**. It may not
> work. If it fails, Meetily falls back to the CPU, which works as in upstream Meetily.
> Reports from Ryzen AI owners (it worked / it failed, plus the log) are very welcome.

**Which laptops:** Ryzen AI 300 ("Strix Point", "Krackan Point"), Ryzen AI Max ("Strix Halo")
and newer, i.e. processors named "AMD Ryzen AI …". The 2023 Ryzen 7040/8040 chips are not
supported and use the CPU.

**What you need:** [AMD Ryzen AI Software 1.9](https://ryzenai.docs.amd.com/en/latest/inst.html)
(free from AMD) and a current AMD NPU driver. Meetily does not bundle AMD's runtime, because its
licence doesn't allow bundling it in an MIT installer; it uses your installed copy.

**What it does when it works:**

| Feature | On AMD | Notes |
|---|---|---|
| Speech (Parakeet NPU model) | AMD NPU through AMD's VitisAI runtime | The first use compiles the model for the NPU in the background, about 15–30 min by AMD's figures; transcription uses the CPU until then (slower: the NPU model's CPU fallback is the full-precision encoder) |
| Summaries | "Qwen3 1.7B on AMD NPU (Experimental)", AMD's own NPU build of the model | Prompts are kept to 3,072 tokens; longer meetings are summarized in parts |
| Speaker identification | CPU | AMD's NPU runs one model at a time, and speech has priority |

**What was tested (on an Intel PC):**

- **Speech model:** the AMD version of the model was built with AMD's published fix and gives
  the same output as the original on the CPU (maximum difference 0.0000028).
- **Summaries:** the code runs end to end with the CPU build of AMD's summary runtime, versions
  0.14 and 0.18, producing correct summaries.
- **Fallbacks:** an AMD laptop was simulated without AMD's software and with a broken AMD
  install. Both fell back to the CPU with a clear message.
- **Intel and Snapdragon:** both still pass their NPU tests.

**Not tested:** anything on a real AMD NPU, including speed, accuracy at AMD's lower precision
(BF16), memory use and the compile time. The AMD runtime versions and driver needs come from
AMD's documentation, not from testing.

## Introduction

Meetily is a privacy-first AI meeting assistant that runs entirely on your local machine. It captures your meetings, transcribes them in real-time, and generates summaries with a local model by default. Audio and transcription never leave your device. If you choose a cloud AI provider for summaries, only the transcript text is sent to it. This makes it the perfect solution for professionals and enterprises who need to maintain complete control over their sensitive information.

## Why Meetily?

While there are many meeting transcription tools available, this solution stands out by offering:

- **Privacy First:** All processing happens locally on your device.
- **Cost-Effective:** Uses open-source AI models instead of expensive APIs.
- **Flexible:** Works offline and supports multiple meeting platforms.
- **Customizable:** Self-host and modify for your specific needs.

<details>

Note: Official builds are only on meetily.ai and github.com/Zackriya-Solutions/meetily/releases.
    
<summary>The Privacy Problem</summary>

Meeting AI tools create significant privacy and compliance risks across all sectors:

- **$4.4M average cost per data breach** (IBM 2024)
- **€5.88 billion in GDPR fines** issued by 2025
- **400+ unlawful recording cases** filed in California this year

Whether you're a defense consultant, enterprise executive, legal professional, or healthcare provider, your sensitive discussions shouldn't live on servers you don't control. Cloud meeting tools promise convenience but deliver privacy nightmares with unclear data storage practices and potential unauthorized access.

**Meetily solves this:** Complete data sovereignty on your infrastructure, zero vendor lock-in, and full control over your sensitive conversations.

</details>

## Features

- **Local First:** All processing is done on your machine. No data ever leaves your computer.
- **Real-time Transcription:** Get a live transcript of your meeting as it happens.
- **AI-Powered Summaries:** Generate summaries of your meetings using powerful language models.
- **Multi-Platform:** Native apps for Windows and macOS (Apple Silicon). On Linux, build from source.
- **Open Source:** Meetily is open source and free to use.
- **Flexible AI Provider Support:** Choose from Ollama (local), Claude, Groq, OpenRouter, or use your own OpenAI-compatible endpoint.

## Installation

### Windows and macOS

| Platform | Download Link | Instructions |
|----------|---------------|-------------|
| **Windows (x64)** | [.exe installer](https://github.com/Zackriya-Solutions/meetily/releases/download/v0.5.0/meetily_0.5.0_x64-setup.exe) | Download and run the installer |
| **macOS (Apple Silicon)** | [.dmg installer](https://github.com/Zackriya-Solutions/meetily/releases/download/v0.5.0/meetily_0.5.0_aarch64.dmg) | Open the installer, drag **Meetily** to Applications, then open it from Applications |

> **Windows compatibility:** The packaged installer uses a Vulkan-enabled Whisper build. It requires an AVX2-capable x64 CPU; AVX-512 is not required. CUDA acceleration requires a source build configured with a compatible NVIDIA CUDA toolchain.

### Linux (recommended): one-line install

Requires x86_64 Linux with glibc 2.35 or newer (.deb preferred, otherwise AppImage).

```sh
curl -fsSL https://raw.githubusercontent.com/Zackriya-Solutions/meetily/main/scripts/install-linux.sh | sh
```

<details>
<summary><b>Linux: installer options and manual installation</b></summary>

Pass options after `sh -s --`:

```sh
# Install the AppImage instead of the .deb
curl -fsSL https://raw.githubusercontent.com/Zackriya-Solutions/meetily/main/scripts/install-linux.sh | sh -s -- --appimage

# Uninstall (keeps your meetings and settings unless you add --purge)
curl -fsSL https://raw.githubusercontent.com/Zackriya-Solutions/meetily/main/scripts/install-linux.sh | sh -s -- --uninstall
```

Run it with `--help` to see all options.

#### Manual install (.deb / AppImage)

| Package | Download Link | Instructions |
|---------|---------------|--------------|
| **.deb** (x64, Debian/Ubuntu-compatible) | [.deb package](https://github.com/Zackriya-Solutions/meetily/releases/download/v0.5.0/meetily_0.5.0_amd64.deb) | `sudo apt install ./meetily_0.5.0_amd64.deb`, or alternatively `sudo dpkg -i meetily_0.5.0_amd64.deb` |
| **AppImage** (x64) | [AppImage](https://github.com/Zackriya-Solutions/meetily/releases/download/v0.5.0/meetily_0.5.0_amd64.AppImage) | `chmod +x meetily_0.5.0_amd64.AppImage`, then `./meetily_0.5.0_amd64.AppImage`. System dependencies still apply; see the [Linux guide](https://github.com/Zackriya-Solutions/meetily/blob/main/docs/building_in_linux.md) |

</details>

To build from source, see [Building on Linux](docs/building_in_linux.md) or [General Build Instructions](docs/BUILDING.md).

## Key Features in Action

### 🎯 Local Transcription

Transcribe meetings entirely on your device using **Whisper** or **Parakeet** models. No cloud required.

<p align="center">
    <img src="docs/home.png" width="650" style="border-radius: 10px;" alt="Meetily Demo" />
</p>

### 📥 Import & Enhance `Beta`

Import existing audio files to generate transcripts, or enhance to re-transcribe any recorded meeting with a different model or language, all processed locally.

> Contributed by [Jeremi Joslin](https://github.com/jeremi), improved by [Vishnu P S](https://github.com/p-s-vishnu) and [Mohammed Safvan](https://github.com/mohammedsafvan)

<p align="center">
    <img src="docs/meetily-export.gif" width="650" style="border-radius: 10px;" alt="Import and Enhance" />
</p>

### 🤖 AI-Powered Summaries

Generate meeting summaries with your choice of AI provider. **Ollama** (local) is recommended, with support for Claude, Groq, OpenRouter, and OpenAI.

<p align="center">
    <img src="docs/summary.png" width="650" style="border-radius: 10px;" alt="Summary generation" />
</p>

<p align="center">
    <img src="docs/editor1.png" width="650" style="border-radius: 10px;" alt="Editor Summary generation" />
</p>

### 🔒 Privacy-First Design

All data stays on your machine. Transcription models, recordings, and transcripts are stored locally.

<p align="center">
    <img src="docs/settings.png" width="650" style="border-radius: 10px;" alt="Local Transcription and storage" />
</p>

### 🌐 Custom OpenAI Endpoint Support

Use your own OpenAI-compatible endpoint for AI summaries. Perfect for organizations with custom AI infrastructure or preferred providers.

<p align="center">
    <img src="docs/custom.png" width="650" style="border-radius: 10px;" alt="Custom OpenAI Endpoint Configuration" />
</p>

### 🎙️ Professional Audio Mixing

Capture microphone and system audio simultaneously with intelligent ducking and clipping prevention.

<p align="center">
    <img src="docs/audio.png" width="650" style="border-radius: 10px;" alt="Device selection" />
</p>

### ⚡ GPU Acceleration

Acceleration depends on the platform and build you use:

- **macOS packages:** Metal and CoreML are enabled automatically.
- **Windows packages:** Whisper is built with Vulkan support.
- **Linux:** Build from source with the acceleration configuration appropriate for your system.

CUDA is available through an appropriately configured NVIDIA source build; the standard Windows installer does not select it automatically.

## System Architecture

Meetily is a single, self-contained application built with [Tauri](https://tauri.app/). It uses a Rust-based backend to handle all the core logic, and a Next.js frontend for the user interface.

For more details, see the [Architecture documentation](docs/architecture.md).

## For Developers

If you want to contribute to Meetily or build it from source, you'll need to have Rust and Node.js installed. For detailed build instructions, please see the [Building from Source guide](docs/BUILDING.md).

## Meetily Pro

<p align="center">
    <img src="docs/pv2.1.png" width="650" style="border-radius: 10px;" alt="Upcoming version" />
</p>

**Meetily PRO** is a professional solution with advanced features for serious users and teams. 

### Community Thank-You Offer

Meetily Community Edition will remain **free and open source (MIT)**. PRO exists for users and teams who want a more advanced meeting workflow, including speaker identification, custom summary templates, advanced exports, auto-meeting detection, and AI assistant integrations (MCP, CLI, webhooks), and self-hosted deployment options for teams.

For the community that helped Meetily grow, we are making the upgrade easier: use coupon code **LAUNCH20** for **20% off Meetily PRO** until the next Meetily Community Edition release.

### Key Advantages Over Community Edition:

- **Custom Summary Templates**: Tailor summaries to your specific workflow and needs
- **Advanced Export Options**: PDF, DOCX, and Markdown exports with formatting
- **Auto-detect and Join Meetings**: Automatic meeting detection and joining
- **Speaker Identification**: Who said what, on your device, live and on imported audio
- **Chat with Meetings**: AI-powered meeting insights and queries *(Coming Soon)*
- **Calendar Integration**: Seamless integration with your calendar *(Coming Soon)*
- **Self-Hosted Deployment**: Deploy on your own infrastructure for teams with our enterprise plan
- **GDPR Compliance Built-In**: Privacy by design architecture with complete audit trails
- **Priority Support**: Dedicated support for PRO users

### Who is PRO for?

- **Teams and organizations** (2-100 users) requiring self-hosted deployment
- **Power users** who need advanced export formats and custom workflows
- **Compliance-focused organizations** requiring GDPR readiness

> **Note:** Meetily Community Edition remains **free & open source forever** (MIT) with local transcription, AI summaries, and core features. PRO is a separate professional solution for users who need enhanced accuracy and advanced capabilities.

Pro is $10/user/month, billed annually, with a 14-day free trial.

For organizations needing 100+ users or managed compliance solutions, explore [https://meetily.ai/](https://meetily.ai/pricing).

**Learn more about pricing and features:** [https://meetily.ai/pro/](https://meetily.ai/pro/)

## Contributing

We welcome contributions to Meetily! Before starting, search existing issues and PRs and read [CONTRIBUTING.md](CONTRIBUTING.md). Coding agents should also follow [AGENTS.md](AGENTS.md). Use the [issue forms](https://github.com/Zackriya-Solutions/meetily/issues/new/choose) for actionable bug reports, feature requests, and documentation problems; ask usage questions in the [Meetily community chat](https://discord.gg/crRymMQBFH).

Thanks for all the contributions. Our community is what makes this project possible.

## License

MIT License - Feel free to use this project for your own purposes.

## Acknowledgments

- We borrowed some code from [Whisper.cpp](https://github.com/ggerganov/whisper.cpp).
- We borrowed some code from [Screenpipe](https://github.com/mediar-ai/screenpipe).
- We borrowed some code from [transcribe-rs](https://crates.io/crates/transcribe-rs).
- Thanks to **NVIDIA** for developing the **Parakeet** model.
- Thanks to [istupakov](https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx) for providing the **ONNX conversion** of the Parakeet model.

## Star History

[![Star History Chart](https://api.star-history.com/chart?repos=Zackriya-Solutions/meetily&type=date&legend=top-left)](https://www.star-history.com/?repos=Zackriya-Solutions%2Fmeetily&type=date&legend=bottom-right)
