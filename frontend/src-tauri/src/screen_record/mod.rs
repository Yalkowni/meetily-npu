//! Screen recording alongside meeting recordings (Windows).
//!
//! When enabled (or requested once from the meeting prompt), Meetily also records the screen
//! with the bundled ffmpeg while a meeting is recorded: Desktop Duplication capture (`ddagrab`)
//! encoded on the GPU's video engine (Intel Quick Sync, then Media Foundation, then x264 as a
//! CPU fallback). When the recording stops, the video is combined with the meeting audio into
//! `<meeting folder>/recording-with-screen.mp4`. Pausing the meeting pauses the video too, so
//! the two stay in sync.

pub mod commands;
#[cfg(windows)]
mod recorder;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct ScreenSettings {
    /// Record the screen with every meeting recording.
    pub enabled: bool,
    /// Which display to capture (0 = first/primary).
    pub display: u32,
    pub fps: u32,
    /// Larger screens are scaled down to this width (keeps files small; text stays readable).
    pub max_width: u32,
}

impl Default for ScreenSettings {
    fn default() -> Self {
        Self { enabled: false, display: 0, fps: 10, max_width: 1920 }
    }
}

/// Name of the combined video in the meeting folder.
pub const OUTPUT_FILE: &str = "recording-with-screen.mp4";
/// Video-only fallback when the meeting has no audio file to combine with.
pub const VIDEO_ONLY_FILE: &str = "screen.mp4";
