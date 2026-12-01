//! Which programs count as meeting apps, and how to name what they are doing.

/// A meeting app the user can enable or disable detection for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeetingApp {
    pub id: &'static str,
    pub name: &'static str,
}

pub const ZOOM: MeetingApp = MeetingApp { id: "zoom", name: "Zoom" };
pub const TEAMS: MeetingApp = MeetingApp { id: "teams", name: "Microsoft Teams" };
pub const MEET: MeetingApp = MeetingApp { id: "meet", name: "Google Meet" };
pub const WEBEX: MeetingApp = MeetingApp { id: "webex", name: "Webex" };
pub const SLACK: MeetingApp = MeetingApp { id: "slack", name: "Slack huddle" };
pub const DISCORD: MeetingApp = MeetingApp { id: "discord", name: "Discord" };
pub const BROWSER: MeetingApp = MeetingApp { id: "browser", name: "Browser call" };

/// All apps, in the order shown in settings.
pub const ALL: &[MeetingApp] = &[ZOOM, TEAMS, MEET, WEBEX, SLACK, DISCORD, BROWSER];

/// Detection is on by default for dedicated meeting apps, off for ones mostly used for chat
/// or for "some website is using the microphone".
pub fn enabled_by_default(app: &MeetingApp) -> bool {
    !matches!(app.id, "discord" | "browser")
}

const BROWSERS: &[&str] = &[
    "chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe", "vivaldi.exe", "arc.exe",
];

/// Classify a program that is using the microphone.
///
/// `program` is the executable file name (desktop apps) or package family name (Store apps),
/// lower-cased. `window_titles` are the titles of that program's visible windows, used to tell
/// which website a browser is calling from.
pub fn classify(program: &str, window_titles: &[String]) -> Option<MeetingApp> {
    let program = program.to_ascii_lowercase();
    let starts = |prefix: &str| program.starts_with(prefix);
    if program == "zoom.exe" || program == "zoomworkplace.exe" {
        return Some(ZOOM);
    }
    if program == "ms-teams.exe" || program == "teams.exe" || starts("msteams_") || starts("microsoftteams_") {
        return Some(TEAMS);
    }
    if matches!(program.as_str(), "webex.exe" | "ciscocollabhost.exe" | "atmgr.exe" | "webexmta.exe" | "ciscowebexstart.exe") {
        return Some(WEBEX);
    }
    if program == "slack.exe" || starts("91750d7e.slack_") {
        return Some(SLACK);
    }
    if program == "discord.exe" || starts("discord") {
        return Some(DISCORD);
    }
    if BROWSERS.contains(&program.as_str()) {
        let has = |needle: &str| window_titles.iter().any(|t| t.contains(needle));
        if has("Meet - ") || has("Google Meet") {
            return Some(MEET);
        }
        if has("Microsoft Teams") {
            return Some(TEAMS);
        }
        if has("Zoom") {
            return Some(ZOOM);
        }
        if has("Webex") {
            return Some(WEBEX);
        }
        if has("Slack") {
            return Some(SLACK);
        }
        if has("Discord") {
            return Some(DISCORD);
        }
        return Some(BROWSER);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn titles(list: &[&str]) -> Vec<String> {
        list.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn desktop_apps_are_recognized_by_program() {
        assert_eq!(classify("Zoom.exe", &[]), Some(ZOOM));
        assert_eq!(classify("ms-teams.exe", &[]), Some(TEAMS));
        assert_eq!(classify("MSTeams_8wekyb3d8bbwe", &[]), Some(TEAMS));
        assert_eq!(classify("CiscoCollabHost.exe", &[]), Some(WEBEX));
        assert_eq!(classify("slack.exe", &[]), Some(SLACK));
        assert_eq!(classify("notepad.exe", &[]), None);
        assert_eq!(classify("meetily.exe", &[]), None);
        assert_eq!(classify("ezstt.exe", &[]), None);
    }

    #[test]
    fn browser_calls_are_named_by_window_title() {
        assert_eq!(classify("chrome.exe", &titles(&["Meet - abc-defg-hij - Google Chrome"])), Some(MEET));
        assert_eq!(classify("msedge.exe", &titles(&["Weekly sync | Microsoft Teams - Work - Microsoft Edge"])), Some(TEAMS));
        assert_eq!(classify("firefox.exe", &titles(&["Inbox - Mozilla Firefox"])), Some(BROWSER));
    }
}
