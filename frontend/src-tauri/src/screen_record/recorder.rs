//! The ffmpeg side of screen recording: pick an encoder, record segments (one per
//! un-paused stretch of the meeting), then join them and add the meeting audio.

use std::io::Write;
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use anyhow::{anyhow, Result};

use super::{ScreenSettings, OUTPUT_FILE, VIDEO_ONLY_FILE};

const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoder {
    /// Intel Quick Sync (GPU video engine, frames never leave the GPU).
    Qsv,
    /// Windows Media Foundation H.264 (whatever hardware encoder the GPU driver provides).
    MediaFoundation,
    /// Software x264 (works everywhere, ~0.3 CPU core at 10 fps 1080p).
    X264,
}

impl Encoder {
    pub fn name(self) -> &'static str {
        match self {
            Encoder::Qsv => "Intel Quick Sync (GPU)",
            Encoder::MediaFoundation => "Media Foundation (GPU)",
            Encoder::X264 => "x264 (CPU)",
        }
    }

    /// Filter chain from ddagrab's GPU frames to the encoder input, plus encoder options.
    fn args(self, width: u32, height: u32) -> Vec<String> {
        let (filter, codec): (String, &str) = match self {
            Encoder::Qsv => (
                format!("hwmap=derive_device=qsv,format=qsv,scale_qsv=w={width}:h={height}"),
                "-c:v h264_qsv -preset veryfast -global_quality 30",
            ),
            Encoder::MediaFoundation => (
                format!("hwdownload,format=bgra,scale={width}:{height},format=nv12"),
                "-c:v h264_mf -b:v 2500k",
            ),
            Encoder::X264 => (
                format!("hwdownload,format=bgra,scale={width}:{height},format=yuv420p"),
                "-c:v libx264 -preset veryfast -crf 30",
            ),
        };
        // The test source is generated on the CPU; upload it so it matches ddagrab's GPU frames.
        let filter = if test_source() { format!("format=bgra,hwupload,{filter}") } else { filter };
        let mut args = vec!["-vf".to_string(), filter];
        args.extend(codec.split(' ').map(String::from));
        args
    }
}

fn ffmpeg() -> Result<PathBuf> {
    crate::audio::ffmpeg::find_ffmpeg_path().ok_or_else(|| anyhow!("ffmpeg not found"))
}

/// ffmpeg input arguments: the desktop (Desktop Duplication, frames stay on the GPU).
///
/// Test mode (`MEETILY_SCREEN_TEST_SOURCE=1`) substitutes a synthetic moving pattern uploaded to
/// the GPU the same way, so the pipeline can be exercised with the screen off or locked.
fn test_source() -> bool {
    std::env::var("MEETILY_SCREEN_TEST_SOURCE").as_deref() == Ok("1")
}

fn input_args(settings: &ScreenSettings) -> Vec<String> {
    let fps = settings.fps.clamp(1, 60);
    let mut args: Vec<String> = Vec::new();
    let source = if test_source() {
        args.push("-re".into()); // generate in real time, like the desktop source
        args.extend(["-init_hw_device".into(), "d3d11va=screen".into(), "-filter_hw_device".into(), "screen".into()]);
        format!("testsrc2=size=2880x1800:rate={fps}")
    } else {
        format!("ddagrab=output_idx={}:framerate={fps}:draw_mouse=1", settings.display)
    };
    args.extend(["-f".into(), "lavfi".into(), "-i".into(), source]);
    args
}

fn run_quiet(args: &[String]) -> Result<std::process::Output> {
    Ok(Command::new(ffmpeg()?)
        .args(args)
        .stdin(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .output()?)
}

/// Capture size of the display, scaled down to `max_width` (even numbers, aspect kept).
fn output_size(settings: &ScreenSettings) -> Result<(u32, u32)> {
    let mut args: Vec<String> = vec!["-hide_banner".into()];
    args.extend(input_args(settings));
    args.extend(["-frames:v".into(), "1".into(), "-f".into(), "null".into(), "-".into()]);
    let output = run_quiet(&args)?;
    let log = String::from_utf8_lossy(&output.stderr);
    let size = log
        .split(|c: char| !(c.is_ascii_digit() || c == 'x'))
        .filter_map(|token| {
            let (w, h) = token.split_once('x')?;
            Some((w.parse::<u32>().ok()?, h.parse::<u32>().ok()?))
        })
        .find(|&(w, h)| w >= 320 && h >= 200)
        .ok_or_else(|| {
            let reason = log.lines().find(|l| l.contains("access denied") || l.contains("rror")).unwrap_or("no video frames");
            if reason.contains("access denied") {
                anyhow!("the screen is off or locked (Windows does not allow capturing it now)")
            } else {
                anyhow!("could not capture display {}: {}", settings.display + 1, reason.trim())
            }
        })?;
    let even = |v: u32| v & !1;
    if size.0 <= settings.max_width {
        return Ok((even(size.0), even(size.1)));
    }
    let height = (size.1 as u64 * settings.max_width as u64 / size.0 as u64) as u32;
    Ok((even(settings.max_width), even(height)))
}

/// First encoder that can encode one second of this display.
fn pick_encoder(settings: &ScreenSettings, size: (u32, u32)) -> Option<Encoder> {
    for encoder in [Encoder::Qsv, Encoder::MediaFoundation, Encoder::X264] {
        let mut args: Vec<String> = vec!["-hide_banner".into(), "-loglevel".into(), "error".into()];
        args.extend(input_args(settings));
        args.extend(["-t".into(), "1".into()]);
        args.extend(encoder.args(size.0, size.1));
        args.extend(["-f".into(), "null".into(), "-".into()]);
        match run_quiet(&args) {
            Ok(output) if output.status.success() => return Some(encoder),
            Ok(output) => log::info!(
                "Screen recording: {} unavailable: {}",
                encoder.name(),
                String::from_utf8_lossy(&output.stderr).lines().last().unwrap_or("")
            ),
            Err(error) => log::info!("Screen recording: {} unavailable: {}", encoder.name(), error),
        }
    }
    None
}

struct Session {
    settings: ScreenSettings,
    dir: PathBuf,
    encoder: Encoder,
    size: (u32, u32),
    /// When the meeting recording started (audio time zero).
    recording_started: Instant,
    /// Where the first segment starts on the audio timeline.
    video_offset: Duration,
    segments: Vec<PathBuf>,
    current: Option<Child>,
}

static SESSION: Mutex<Option<Session>> = Mutex::new(None);
/// Encoder that worked last time, per display (probing costs a few seconds).
static LAST_ENCODER: Mutex<Option<(u32, Encoder)>> = Mutex::new(None);

pub fn last_encoder() -> Option<Encoder> {
    LAST_ENCODER.lock().unwrap_or_else(|e| e.into_inner()).map(|(_, e)| e)
}

pub fn is_recording() -> bool {
    SESSION.lock().unwrap_or_else(|e| e.into_inner()).is_some()
}

fn spawn_segment(session: &mut Session) -> Result<()> {
    let path = session.dir.join(format!(".screen-part{}.mp4", session.segments.len()));
    let mut args: Vec<String> = vec!["-hide_banner".into(), "-loglevel".into(), "error".into()];
    args.extend(input_args(&session.settings));
    args.extend(session.encoder.args(session.size.0, session.size.1));
    // Fragmented MP4: still playable if Meetily or the PC crashes mid-meeting.
    args.extend(["-movflags".into(), "+frag_keyframe+empty_moov+default_base_moof".into(), "-y".into()]);
    args.push(path.to_string_lossy().into_owned());
    let child = Command::new(ffmpeg()?)
        .args(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()?;
    if session.segments.is_empty() {
        session.video_offset = session.recording_started.elapsed();
    }
    session.segments.push(path);
    session.current = Some(child);
    Ok(())
}

/// Ask ffmpeg to finish the file ("q" on stdin), killing it if it does not exit in time.
fn stop_segment(session: &mut Session) {
    let Some(mut child) = session.current.take() else { return };
    if let Some(stdin) = child.stdin.as_mut() {
        let _ = stdin.write_all(b"q\n");
        let _ = stdin.flush();
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return,
            Ok(None) if Instant::now() < deadline => std::thread::sleep(Duration::from_millis(100)),
            _ => {
                log::warn!("Screen recording: ffmpeg did not stop in time; killing it");
                let _ = child.kill();
                let _ = child.wait();
                return;
            }
        }
    }
}

/// Start recording the screen into `dir` (blocking: probes the display and encoder first).
pub fn start(settings: ScreenSettings, dir: PathBuf, recording_started: Instant) -> Result<Encoder> {
    if is_recording() {
        return Err(anyhow!("screen recording already running"));
    }
    std::fs::create_dir_all(&dir)?;
    let size = output_size(&settings)?;
    let cached = LAST_ENCODER.lock().unwrap_or_else(|e| e.into_inner()).filter(|(d, _)| *d == settings.display).map(|(_, e)| e);
    let encoder = match cached {
        Some(encoder) => encoder,
        None => pick_encoder(&settings, size).ok_or_else(|| anyhow!("no working video encoder"))?,
    };
    let mut session = Session {
        settings,
        dir,
        encoder,
        size,
        recording_started,
        video_offset: Duration::ZERO,
        segments: Vec::new(),
        current: None,
    };
    spawn_segment(&mut session)?;
    log::info!(
        "Screen recording: display {} at {}x{}, {} fps, {}",
        session.settings.display, size.0, size.1, session.settings.fps, encoder.name()
    );
    *LAST_ENCODER.lock().unwrap_or_else(|e| e.into_inner()) = Some((session.settings.display, encoder));
    *SESSION.lock().unwrap_or_else(|e| e.into_inner()) = Some(session);
    Ok(encoder)
}

pub fn pause() {
    if let Some(session) = SESSION.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        stop_segment(session);
    }
}

pub fn resume() {
    if let Some(session) = SESSION.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        if session.current.is_none() {
            if let Err(error) = spawn_segment(session) {
                log::warn!("Screen recording: could not resume: {}", error);
            }
        }
    }
}

fn ffmpeg_ok(args: &[String]) -> Result<()> {
    let output = run_quiet(args)?;
    if output.status.success() {
        Ok(())
    } else {
        Err(anyhow!("ffmpeg failed: {}", String::from_utf8_lossy(&output.stderr).lines().last().unwrap_or("")))
    }
}

/// Stop recording and produce the final file in `meeting_folder` (or the recording directory).
/// Returns the path of the finished video.
pub fn stop(meeting_folder: Option<PathBuf>) -> Result<Option<PathBuf>> {
    let Some(mut session) = SESSION.lock().unwrap_or_else(|e| e.into_inner()).take() else {
        return Ok(None);
    };
    stop_segment(&mut session);
    let folder = meeting_folder.unwrap_or_else(|| session.dir.clone());
    std::fs::create_dir_all(&folder)?;
    let segments: Vec<PathBuf> = session.segments.iter().filter(|p| p.metadata().map_or(false, |m| m.len() > 0)).cloned().collect();
    if segments.is_empty() {
        return Err(anyhow!("no video was recorded"));
    }

    // Join the paused/resumed parts.
    let (video, joined) = if segments.len() == 1 {
        (segments[0].clone(), None)
    } else {
        let list = session.dir.join(".screen-parts.txt");
        let entries: String = segments
            .iter()
            .map(|p| format!("file '{}'\n", p.to_string_lossy().replace('\\', "/").replace('\'', "'\\''")))
            .collect();
        std::fs::write(&list, entries)?;
        let joined = session.dir.join(".screen-joined.mp4");
        let args: Vec<String> = ["-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i"]
            .iter()
            .map(|s| s.to_string())
            .chain([list.to_string_lossy().into_owned(), "-c".into(), "copy".into(), "-y".into(), joined.to_string_lossy().into_owned()])
            .collect();
        ffmpeg_ok(&args)?;
        let _ = std::fs::remove_file(&list);
        (joined.clone(), Some(joined))
    };

    // Add the meeting audio, shifting the video to where it started on the audio timeline.
    let audio = folder.join("audio.mp4");
    let output = if audio.exists() {
        let output = folder.join(OUTPUT_FILE);
        let offset = format!("{:.3}", session.video_offset.as_secs_f64());
        let args: Vec<String> = ["-hide_banner", "-loglevel", "error", "-itsoffset", &offset, "-i"]
            .iter()
            .map(|s| s.to_string())
            .chain([
                video.to_string_lossy().into_owned(),
                "-i".into(),
                audio.to_string_lossy().into_owned(),
                "-map".into(), "0:v".into(), "-map".into(), "1:a".into(),
                "-c".into(), "copy".into(), "-movflags".into(), "+faststart".into(), "-y".into(),
                output.to_string_lossy().into_owned(),
            ])
            .collect();
        ffmpeg_ok(&args)?;
        output
    } else {
        let output = folder.join(VIDEO_ONLY_FILE);
        std::fs::copy(&video, &output)?;
        output
    };

    for part in session.segments.iter().chain(joined.iter()) {
        let _ = std::fs::remove_file(part);
    }
    log::info!("Screen recording saved: {}", output.display());
    Ok(Some(output))
}

/// The finished screen recording in a meeting folder, if there is one.
pub fn find(folder: &Path) -> Option<PathBuf> {
    [OUTPUT_FILE, VIDEO_ONLY_FILE].iter().map(|name| folder.join(name)).find(|p| p.exists())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn duration_secs(file: &Path, stream: &str) -> Option<f64> {
        let output = run_quiet(&["-hide_banner".into(), "-i".into(), file.to_string_lossy().into_owned()]).ok()?;
        let log = String::from_utf8_lossy(&output.stderr).to_string();
        if !log.contains(stream) {
            return None;
        }
        let d = log.split("Duration: ").nth(1)?.split(',').next()?;
        let parts: Vec<f64> = d.split(':').filter_map(|p| p.parse().ok()).collect();
        Some(parts[0] * 3600.0 + parts[1] * 60.0 + parts[2])
    }

    /// Record 3 s, pause 2 s, record 3 s, stop: the parts must join into ~6 s of video and get
    /// the meeting audio. Needs ffmpeg on PATH and a GPU:
    /// `$env:MEETILY_SCREEN_TEST_SOURCE='1'; cargo test --lib screen_record -- --ignored --nocapture`
    #[test]
    #[ignore = "runs ffmpeg with a synthetic GPU video source"]
    fn pause_resume_join_and_mux() {
        std::env::set_var("MEETILY_SCREEN_TEST_SOURCE", "1");
        let dir = std::env::temp_dir().join(format!("meetily-screen-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let audio = dir.join("audio.mp4");
        let made = run_quiet(&[
            "-hide_banner".into(), "-loglevel".into(), "error".into(), "-f".into(), "lavfi".into(),
            "-i".into(), "sine=frequency=440:duration=7".into(), "-c:a".into(), "aac".into(), "-y".into(),
            audio.to_string_lossy().into_owned(),
        ])
        .unwrap();
        assert!(made.status.success());

        let settings = ScreenSettings { enabled: true, display: 0, fps: 10, max_width: 1280 };
        let encoder = start(settings, dir.clone(), Instant::now()).expect("start");
        println!("RESULT encoder {}", encoder.name());
        std::thread::sleep(Duration::from_secs(3));
        pause();
        std::thread::sleep(Duration::from_secs(2));
        resume();
        std::thread::sleep(Duration::from_secs(3));
        let output = stop(Some(dir.clone())).expect("stop").expect("a video");

        assert_eq!(output.file_name().unwrap(), OUTPUT_FILE);
        let video = duration_secs(&output, "Video: h264").expect("video stream");
        assert!(duration_secs(&output, "Audio: aac").is_some(), "audio stream missing");
        println!("RESULT combined duration {:.2} s", video);
        assert!((5.0..=8.5).contains(&video), "expected ~6-7 s, got {video}");
        let leftovers: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name()).filter(|n| n.to_string_lossy().starts_with(".screen")).collect();
        assert!(leftovers.is_empty(), "temporary parts left behind: {leftovers:?}");
        std::fs::remove_dir_all(&dir).ok();
    }
}
