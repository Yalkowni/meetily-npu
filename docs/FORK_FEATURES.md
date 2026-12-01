# Fork features: how they work and how they were tested

All of these run on the device. Test machine: Core Ultra 9 386H (Intel NPU, driver
32.0.100.5600), Windows 11 25H2. The NPU encoder itself is covered in
[NPU_ACCELERATION.md](NPU_ACCELERATION.md).

## Speaker identification

- **What it does.** Each transcribed speech segment gets a voiceprint from WeSpeaker
  ResNet34-LM (sherpa-onnx export, CC BY 4.0). The 25 MB model is downloaded once and
  SHA-256 verified.
- **How it labels.** An online cosine clusterer (threshold 0.4) turns voiceprints into
  "Speaker 1", "Speaker 2", … labels that stay consistent within a recording.
- **Where it runs.** With the `openvino` feature the model runs on the Intel NPU (fixed 6 s
  input, `feats[1,598,80]`); otherwise on one CPU thread. Kaldi-compatible fbank features are
  computed in Rust and checked against kaldi-native-fbank reference values.
- **Off by default.** Turn it on under Settings → Transcription.

**Tested:** 9 synthetic meetings with 2, 4 and 6 speakers built from LibriSpeech
(`diarization_accuracy`, an ignored test):

| | Accuracy per meeting | Time per segment |
|---|---|---|
| NPU | 87.5–100% (mean 97.5%) | 4.9 ms |
| CPU | identical labels | 267 ms |

Errors come from extra speakers being split off (for example, 6 real speakers found as 8).
Overlapping speech is attributed to one speaker.

## Hold-to-dictate

- **How you use it.** Hold the dictation key in any app, speak, and release. The transcript
  is pasted into the focused app. It uses the Parakeet engine that is already loaded, so on
  Intel it runs on the NPU and no second model is needed.
- **The key.**
  - The default is the **Copilot key**, which Windows sends as Win+Shift+F23. Meetily
    swallows that key and masks the Win press, so neither Copilot nor the Start menu opens.
  - Other keys: Right Ctrl, Right Alt, Scroll Lock, Pause, F13–F20.
  - Pressing another key while holding cancels, because the key was being used as a shortcut.
- **Inserting the text.** It is pasted with Ctrl+V and your clipboard text is put back
  afterwards; the dictated text is kept out of clipboard history. Alternatively it can be
  typed as keystrokes.
- **The indicator.** A small "Listening / Transcribing" pill with a level meter. It never
  takes focus.
- **Options:** hold or toggle mode; presses under 300 ms are ignored; optional
  always-open microphone with 0.3 s pre-roll; "Start Meetily when I sign in", which opens it
  in the tray.
- **Model stays loaded.** While dictation is on, the model is kept loaded after recordings
  and imports.

**Tested** end to end with simulated key presses and a 7 s LibriSpeech utterance in place of
the microphone (`MEETILY_DICTATION_TEST=1`, `MEETILY_DICTATION_TEST_WAV`):

| Case | Result |
|---|---|
| Hold F13 2 s, paste mode | Correct transcript pasted into the focused text box ~250 ms after release; clipboard restored; focus kept |
| Indicator | "Listening…" pill with live level meter at the top of the screen; focus never moved |
| Tap shorter than 300 ms | Nothing inserted |
| Shift pressed while holding | Cancelled, nothing inserted |
| Toggle mode + typing | Full transcript typed |

## Meeting detection

- **How it detects a call.** Every 3 s it asks Windows which processes have an *active
  microphone capture session*, on every active microphone (the same data as the volume
  mixer). WebView2 helper processes are attributed to their host app (for example, the new
  Teams).
- **How it names the app.**
  - Desktop apps are recognized by executable: Zoom, Teams, Webex, Slack, Discord.
  - Browsers (Chrome, Edge, Firefox, Brave, Opera, Vivaldi, Arc) are named by window title:
    Google Meet, Teams on the web, and so on.
  - Meetily itself, dictation apps and unknown programs are ignored.
- **Modes:**
  - **Ask** (default): a small card in the bottom-right corner, "Zoom call detected — Record /
    Not now". It never takes focus. "Not now", or no answer within 60 s, silences that call
    until it ends.
  - **Auto:** starts recording right away.
  - **Stop when the call ends** (on by default): 20 s after the meeting app releases the
    microphone, but only for recordings that detection started.
- **Why not the registry.** The CapabilityAccessManager registry store looks like the obvious
  source, but it is not kept up to date on Windows 11 25H2. Its newest entry on the test
  machine was weeks old, even for apps used daily.

**Tested** with a stand-in `Zoom.exe` that holds the microphone through WASAPI, the way
meeting apps do:

| Case | Result |
|---|---|
| Ask mode, call starts | Prompt "Zoom call detected" shown ~3 s later |
| "Not now" | Prompt closed; not shown again during that call |
| Auto mode | Recording started ~1 s after detection; call ended → recording stopped and saved ~25 s later |
| Live probe | EZSTT and Meetily holding the mic were seen and correctly not treated as meetings |

## Screen recording

- **Capture and encoding.** Optional screen video during meeting recordings, using the
  bundled ffmpeg 8:
  - capture through Desktop Duplication (`ddagrab`, frames stay on the GPU);
  - encoded with Intel Quick Sync, falling back to Media Foundation and then x264.
- **Merging.** On stop the video is merged with the meeting audio into
  `recording-with-screen.mp4` in the meeting folder, shifted to its start time on the audio
  timeline.
- **Pause and resume.** Each un-paused stretch is a separate part, so video and audio stay in
  sync. The parts are fragmented MP4, so they are playable even after a crash.
- **Where it shows up.** The meeting prompt offers "Record + screen", and a meeting's page
  shows a "Video" button.
- **Limitation.** Windows does not allow capture while the screen is off or locked, for
  example with the lid closed. The audio recording carries on and the app reports why.

**Tested:**

| Case | Result |
|---|---|
| Encoder cost, 2880×1800 desktop at 10 fps, scaled to 1920×1200 | Quick Sync ~0.13 CPU core, x264 ~0.3 |
| Detected call with a synthetic GPU source (`MEETILY_SCREEN_TEST_SOURCE=1`) | Video and audio merged, offset 0.8 s, temporary parts removed |
| `pause_resume_join_and_mux` (ignored test): 3 s, pause 2 s, 3 s | Parts joined, audio merged, no leftovers |
| Real desktop capture | Tested before the lid was closed: all three encoders produce valid files |

## Speaker names and the voice library

- **Renaming.** Click a speaker label in a meeting's transcript and type a name. Every line
  from that speaker in the meeting is renamed.
- **Remembering voices.** Each recording or import saves its speakers' voiceprints
  (averaged WeSpeaker embeddings) to `speakers.json` in the meeting folder. With "Remember
  this voice" ticked, the name and voiceprint go into a local voice library (`voices.json`
  in the app data folder); renaming the same person in later meetings refines it.
- **Automatic labels.** During a recording, a new speaker whose voice matches a saved one
  (cosine similarity ≥ 0.5) is labelled by name instead of "Speaker N". Each name is used once
  per meeting. The match is checked as a speaker appears and again as their voiceprint settles.
- **Managing.** Settings → Transcription lists remembered voices with a Forget button.
- **Older meetings** have no saved voiceprints, so renaming only changes the transcript.

## Action items

- **Where they come from.** Parsed from the summary's "Action items", "Next steps",
  "To-do", "Follow-up" or "Deliverables" section. Handles bullet lists, nested groups,
  checkboxes, "Owner: task", "**Owner** – task", "by Thursday" deadlines, and the tables that
  Meetily's own templates ask for (including a Status column).
- **Checklist.** Shown at the top of the Summary tab; ticks are saved and survive a summary
  regeneration for items whose text didn't change.
- **Sharing.** "Copy" gives a Markdown checklist; "Follow-up email" gives a plain-text email
  with the meeting recap and the open items.

## Ask your meetings

- **Indexing.** Transcripts are split into ~110-word passages that keep speaker turns and
  timestamps; summaries are split at headings. Passages are embedded with
  multilingual-e5-small (MIT licence, int8 ONNX, 118 MB, downloaded once with SHA-256 checks)
  on the CPU and stored in the app database. Only new or changed meetings are re-indexed.
- **Answering.** The question is embedded, the best passages are picked (at most 4 per
  meeting, 8 in total), and your configured summary model answers from them, citing sources
  as [1], [2]… Source cards open the meeting.
- **Languages.** The embedding model is multilingual: a German question finds an English
  meeting.

**Tested** (fresh database, two meetings, Core Ultra 9):

| Case | Result |
|---|---|
| Index 2 meetings (9 passages), then re-index | 1.1 s; second run re-embeds nothing |
| Retrieval latency | 4–5 ms per question |
| "Wo findet das Offsite statt?" | Top result is the (English) offsite meeting |
| Three questions answered by Qwen3 1.7B on the Intel NPU | All correct, all cited, 1.1–3.7 s each |
| Action-item parser, voice library, passage splitting | Unit tests (321 app tests pass) |
