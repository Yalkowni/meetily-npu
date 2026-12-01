//! "Ask your meetings": transcripts and summaries split into passages, embedded with
//! multilingual-e5-small and stored in SQLite; questions retrieve the closest passages and the
//! user's summary model answers from them with numbered citations.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::Result;
use serde::Serialize;
use sha2::{Digest, Sha256};
use sqlx::{Row, SqlitePool};

use super::embedder;

/// Transcript passage target: long enough to carry a topic, short enough to cite precisely.
const PASSAGE_WORDS: usize = 110;
const SUMMARY_SECTION_WORDS: usize = 180;
/// Passages handed to the language model.
const TOP_K: usize = 8;
/// At most this many passages from one meeting, so answers can draw on several meetings.
const PER_MEETING: usize = 4;

#[derive(Debug, Clone, PartialEq)]
pub struct Passage {
    pub kind: &'static str,
    pub start_time: Option<f64>,
    pub speaker: Option<String>,
    pub text: String,
}

/// Group consecutive transcript segments into passages of ~110 words, keeping speaker turns
/// visible ("Priya: ...") so answers can say who said what.
pub fn transcript_passages(segments: &[(String, Option<f64>, Option<String>)]) -> Vec<Passage> {
    let mut passages = Vec::new();
    let mut words = 0usize;
    let mut text = String::new();
    let mut start: Option<f64> = None;
    let mut first_speaker: Option<String> = None;
    let mut last_speaker: Option<String> = None;
    for (segment, time, speaker) in segments {
        let segment = segment.trim();
        if segment.is_empty() {
            continue;
        }
        if text.is_empty() {
            start = *time;
            first_speaker = speaker.clone();
        }
        if speaker.is_some() && *speaker != last_speaker {
            if !text.is_empty() {
                text.push('\n');
            }
            text.push_str(&format!("{}: ", speaker.as_deref().unwrap_or_default()));
        } else if !text.is_empty() {
            text.push(' ');
        }
        last_speaker = speaker.clone();
        text.push_str(segment);
        words += segment.split_whitespace().count();
        if words >= PASSAGE_WORDS {
            passages.push(Passage { kind: "transcript", start_time: start, speaker: first_speaker.take(), text: std::mem::take(&mut text) });
            words = 0;
            last_speaker = None;
        }
    }
    if !text.is_empty() {
        passages.push(Passage { kind: "transcript", start_time: start, speaker: first_speaker, text });
    }
    passages
}

/// Summary Markdown split at headings into sections of at most ~180 words.
pub fn summary_passages(markdown: &str) -> Vec<Passage> {
    let mut passages = Vec::new();
    let mut current = String::new();
    let flush = |current: &mut String, passages: &mut Vec<Passage>| {
        let text = super::action_items::plain(current.trim());
        if text.split_whitespace().count() >= 4 {
            passages.push(Passage { kind: "summary", start_time: None, speaker: None, text });
        }
        current.clear();
    };
    for line in markdown.lines() {
        let heading = line.trim_start().starts_with('#');
        if (heading && !current.trim().is_empty()) || current.split_whitespace().count() >= SUMMARY_SECTION_WORDS {
            flush(&mut current, &mut passages);
        }
        current.push_str(line.trim_start_matches('#').trim());
        current.push('\n');
    }
    flush(&mut current, &mut passages);
    passages
}

async fn summary_markdown(pool: &SqlitePool, meeting_id: &str) -> Option<String> {
    let result: Option<String> = sqlx::query_scalar("SELECT result FROM summary_processes WHERE meeting_id = ? AND status = 'completed'")
        .bind(meeting_id)
        .fetch_optional(pool)
        .await
        .ok()
        .flatten()
        .flatten();
    let value: serde_json::Value = serde_json::from_str(&result?).ok()?;
    value.get("markdown").and_then(|m| m.as_str()).map(str::to_string).filter(|m| !m.trim().is_empty())
}

pub(crate) async fn meeting_summary_markdown(pool: &SqlitePool, meeting_id: &str) -> Option<String> {
    summary_markdown(pool, meeting_id).await
}

async fn segments(pool: &SqlitePool, meeting_id: &str) -> Result<Vec<(String, Option<f64>, Option<String>)>> {
    let rows = sqlx::query(
        "SELECT transcript, audio_start_time, speaker FROM transcripts WHERE meeting_id = ? ORDER BY COALESCE(audio_start_time, 0), timestamp",
    )
    .bind(meeting_id)
    .fetch_all(pool)
    .await?;
    Ok(rows
        .iter()
        .map(|r| (r.get::<String, _>("transcript"), r.get::<Option<f64>, _>("audio_start_time"), r.get::<Option<String>, _>("speaker")))
        .collect())
}

fn fingerprint(segments: &[(String, Option<f64>, Option<String>)], summary: Option<&str>) -> String {
    let mut hasher = Sha256::new();
    for (text, time, speaker) in segments {
        hasher.update(text.as_bytes());
        hasher.update(time.unwrap_or(-1.0).to_le_bytes());
        hasher.update(speaker.as_deref().unwrap_or("").as_bytes());
    }
    hasher.update(summary.unwrap_or("").as_bytes());
    format!("{:x}", hasher.finalize())
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct IndexReport {
    pub meetings: usize,
    pub reindexed: usize,
    pub passages: usize,
}

/// Index meetings that are new or changed since they were last indexed; drop index entries of
/// deleted meetings. `progress(done, total)` reports meetings processed.
pub async fn update_index(pool: &SqlitePool, models_dir: &Path, progress: impl Fn(usize, usize)) -> Result<IndexReport> {
    let meetings: Vec<String> = sqlx::query_scalar("SELECT id FROM meetings").fetch_all(pool).await?;
    sqlx::query("DELETE FROM search_chunks WHERE meeting_id NOT IN (SELECT id FROM meetings)").execute(pool).await?;
    sqlx::query("DELETE FROM search_index_state WHERE meeting_id NOT IN (SELECT id FROM meetings)").execute(pool).await?;
    let mut report = IndexReport { meetings: meetings.len(), reindexed: 0, passages: 0 };
    for (n, meeting_id) in meetings.iter().enumerate() {
        progress(n, meetings.len());
        let segs = segments(pool, meeting_id).await?;
        let summary = summary_markdown(pool, meeting_id).await;
        let print = fingerprint(&segs, summary.as_deref());
        let stored: Option<(String, String)> = sqlx::query_as("SELECT fingerprint, model FROM search_index_state WHERE meeting_id = ?")
            .bind(meeting_id)
            .fetch_optional(pool)
            .await?;
        if stored.as_ref().is_some_and(|(f, m)| *f == print && m == embedder::MODEL_ID) {
            continue;
        }
        let mut passages = transcript_passages(&segs);
        if let Some(md) = &summary {
            passages.extend(summary_passages(md));
        }
        let inputs: Vec<String> = passages.iter().map(|p| format!("passage: {}", p.text)).collect();
        let dir = models_dir.to_path_buf();
        let vectors = tokio::task::spawn_blocking(move || embedder::embed(&dir, &inputs)).await??;

        let mut tx = pool.begin().await?;
        sqlx::query("DELETE FROM search_chunks WHERE meeting_id = ?").bind(meeting_id).execute(&mut *tx).await?;
        for (passage, vector) in passages.iter().zip(&vectors) {
            sqlx::query("INSERT INTO search_chunks (id, meeting_id, kind, start_time, speaker, text, embedding) VALUES (?, ?, ?, ?, ?, ?, ?)")
                .bind(uuid::Uuid::new_v4().to_string())
                .bind(meeting_id)
                .bind(passage.kind)
                .bind(passage.start_time)
                .bind(&passage.speaker)
                .bind(&passage.text)
                .bind(embedder::to_bytes(vector))
                .execute(&mut *tx)
                .await?;
        }
        sqlx::query("INSERT OR REPLACE INTO search_index_state (meeting_id, fingerprint, model, indexed_at) VALUES (?, ?, ?, ?)")
            .bind(meeting_id)
            .bind(&print)
            .bind(embedder::MODEL_ID)
            .bind(chrono::Utc::now().to_rfc3339())
            .execute(&mut *tx)
            .await?;
        tx.commit().await?;
        report.reindexed += 1;
        report.passages += passages.len();
    }
    progress(meetings.len(), meetings.len());
    Ok(report)
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Source {
    pub number: usize,
    pub meeting_id: String,
    pub meeting_title: String,
    pub meeting_date: String,
    pub kind: String,
    pub start_time: Option<f64>,
    pub text: String,
    pub score: f32,
}

/// The passages closest to the question, at most PER_MEETING per meeting.
pub async fn retrieve(pool: &SqlitePool, models_dir: &Path, question: &str, k: usize) -> Result<Vec<Source>> {
    let dir = models_dir.to_path_buf();
    let query = vec![format!("query: {}", question)];
    let q = tokio::task::spawn_blocking(move || embedder::embed(&dir, &query)).await??.remove(0);
    let rows = sqlx::query(
        "SELECT c.meeting_id, c.kind, c.start_time, c.text, c.embedding, m.title, m.created_at
         FROM search_chunks c JOIN meetings m ON m.id = c.meeting_id",
    )
    .fetch_all(pool)
    .await?;
    let mut scored: Vec<(f32, usize)> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| (embedder::cosine(&q, &embedder::from_bytes(&r.get::<Vec<u8>, _>("embedding"))), i))
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut per_meeting: HashMap<String, usize> = HashMap::new();
    let mut sources = Vec::new();
    for (score, i) in scored {
        let r = &rows[i];
        let meeting_id: String = r.get("meeting_id");
        let used = per_meeting.entry(meeting_id.clone()).or_default();
        if *used >= PER_MEETING {
            continue;
        }
        *used += 1;
        sources.push(Source {
            number: sources.len() + 1,
            meeting_id,
            meeting_title: r.get("title"),
            meeting_date: r.get::<String, _>("created_at").chars().take(10).collect(),
            kind: r.get("kind"),
            start_time: r.get("start_time"),
            text: r.get("text"),
            score,
        });
        if sources.len() == k {
            break;
        }
    }
    Ok(sources)
}

fn clock(seconds: f64) -> String {
    let s = seconds.max(0.0) as u64;
    if s >= 3600 { format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60) } else { format!("{}:{:02}", s / 60, s % 60) }
}

pub fn build_prompt(question: &str, sources: &[Source]) -> (String, String) {
    let system = "You answer questions about the user's own past meetings using only the numbered sources \
provided. Cite every fact with its source number in square brackets, like [2]. If the sources do not \
contain the answer, say that you could not find it in the meetings. Be concise. Answer in the language \
of the question.";
    let mut user = String::from("Sources:\n");
    for s in sources {
        let when = match s.start_time {
            Some(t) => format!(" at {}", clock(t)),
            None => if s.kind == "summary" { " (summary)".to_string() } else { String::new() },
        };
        user.push_str(&format!("[{}] \"{}\", {}{}:\n{}\n\n", s.number, s.meeting_title, s.meeting_date, when, s.text));
    }
    // Small models follow instructions at the end of the prompt most reliably.
    user.push_str(&format!(
        "Question: {}\n\nAnswer in 1-5 short sentences. State only facts that appear in the sources, in their \
own words; do not add or combine details. End every sentence with the number of the source it comes from \
in square brackets, for example: \"The launch moved to May [2].\"",
        question
    ));
    (system.to_string(), user)
}

pub async fn answer(
    pool: &SqlitePool,
    app_data_dir: &PathBuf,
    system: &str,
    user: &str,
) -> std::result::Result<String, String> {
    use crate::database::repositories::setting::SettingsRepository;
    use crate::summary::llm_client::{generate_summary, LLMProvider};

    let config = SettingsRepository::get_model_config(pool)
        .await
        .map_err(|e| e.to_string())?
        .ok_or("No summary model is configured. Choose one in Settings > Summary.")?;
    let provider = LLMProvider::from_str(&config.provider)?;
    let mut api_key = String::new();
    let mut custom_endpoint = None;
    let mut max_tokens = None;
    let mut temperature = None;
    let mut top_p = None;
    let mut model = config.model.clone();
    match provider {
        LLMProvider::Ollama | LLMProvider::BuiltInAI => {}
        LLMProvider::CustomOpenAI => {
            let custom = SettingsRepository::get_custom_openai_config(pool)
                .await
                .map_err(|e| e.to_string())?
                .ok_or("Custom OpenAI provider selected but not configured")?;
            custom_endpoint = Some(custom.endpoint);
            api_key = custom.api_key.unwrap_or_default();
            max_tokens = custom.max_tokens.map(|t| t as u32);
            temperature = custom.temperature;
            top_p = custom.top_p;
            model = custom.model;
        }
        _ => {
            api_key = SettingsRepository::get_api_key(pool, &config.provider)
                .await
                .map_err(|e| e.to_string())?
                .filter(|k| !k.is_empty())
                .ok_or_else(|| format!("No API key for {}", config.provider))?;
        }
    }
    let client = reqwest::Client::new();
    let completion = generate_summary(
        &client,
        &provider,
        &model,
        &api_key,
        system,
        user,
        config.ollama_endpoint.as_deref(),
        custom_endpoint.as_deref(),
        max_tokens.or(Some(700)),
        temperature.or(Some(0.2)),
        top_p,
        Some(app_data_dir),
        None,
    )
    .await?;
    Ok(crate::summary::processor::clean_llm_markdown_detailed(&completion.content).markdown)
}

/// Retrieve and answer. Exposed for the end-to-end test.
pub async fn ask(pool: &SqlitePool, app_data_dir: &PathBuf, models_dir: &Path, question: &str) -> Result<(Option<String>, Option<String>, Vec<Source>)> {
    let sources = retrieve(pool, models_dir, question, TOP_K).await?;
    if sources.is_empty() {
        return Ok((None, Some("No meetings are indexed yet.".into()), sources));
    }
    let (system, user) = build_prompt(question, &sources);
    Ok(match answer(pool, app_data_dir, &system, &user).await {
        Ok(text) => (Some(text), None, sources),
        Err(error) => (None, Some(error), sources),
    })
}

/// End to end on a fresh database: index two meetings with the real embedding model, retrieve
/// for English and German questions, and answer with the built-in NPU summarizer.
///   SEARCH_MODELS_DIR=<dir with search/e5-small-*.{onnx,json}> SEARCH_TRANSCRIPT=<meeting text>
///   SEARCH_APP_DATA=<app data with models/summary/<npu model>>  (optional, enables the answer step)
/// `cargo test --release --features openvino --lib ask_end_to_end -- --ignored --nocapture`
#[cfg(test)]
mod end_to_end {
    use super::*;

    async fn database() -> SqlitePool {
        let pool = sqlx::sqlite::SqlitePoolOptions::new().max_connections(1).connect("sqlite::memory:").await.unwrap();
        sqlx::migrate!("./migrations").run(&pool).await.unwrap();
        pool
    }

    async fn add_meeting(pool: &SqlitePool, id: &str, title: &str, lines: &[(String, String)], summary: Option<&str>) {
        sqlx::query("INSERT INTO meetings (id, title, created_at, updated_at) VALUES (?, ?, '2026-12-01T10:00:00Z', '2026-12-01T10:00:00Z')")
            .bind(id).bind(title).execute(pool).await.unwrap();
        for (i, (speaker, text)) in lines.iter().enumerate() {
            sqlx::query("INSERT INTO transcripts (id, meeting_id, transcript, timestamp, audio_start_time, speaker) VALUES (?, ?, ?, ?, ?, ?)")
                .bind(format!("{}-{}", id, i)).bind(id).bind(text).bind("2026-12-01T10:00:00Z").bind(i as f64 * 7.0).bind(speaker)
                .execute(pool).await.unwrap();
        }
        if let Some(md) = summary {
            sqlx::query("INSERT INTO summary_processes (meeting_id, status, created_at, updated_at, result) VALUES (?, 'completed', '', '', ?)")
                .bind(id).bind(serde_json::json!({ "markdown": md }).to_string()).execute(pool).await.unwrap();
        }
    }

    #[tokio::test]
    #[ignore = "needs the embedding model files (and optionally the NPU summary model)"]
    async fn ask_end_to_end() {
        let models = PathBuf::from(std::env::var("SEARCH_MODELS_DIR").expect("set SEARCH_MODELS_DIR"));
        let transcript = std::fs::read_to_string(std::env::var("SEARCH_TRANSCRIPT").expect("set SEARCH_TRANSCRIPT")).unwrap();
        // "Speaker 3: text" lines -> (speaker, text)
        let lines: Vec<(String, String)> = transcript
            .lines()
            .filter_map(|l| l.split_once(": "))
            .map(|(s, t)| (s.to_string(), t.to_string()))
            .collect();
        let pool = database().await;
        add_meeting(&pool, "sync", "Weekly product sync", &lines, Some("## Summary\nRelease 4.2 moved from the 14th to the 21st because of an Android upload crash.\n## Action items\n- Marco: fix the upload crash by Thursday\n")).await;
        let other: Vec<(String, String)> = [
            "Let's plan the team offsite in March, probably in Lisbon.",
            "Hotel options are near the river; budget is around twelve thousand euros.",
            "Sam will book flights once we confirm the dates next week.",
        ]
        .iter()
        .map(|t| ("Speaker 1".to_string(), t.to_string()))
        .collect();
        add_meeting(&pool, "offsite", "Offsite planning", &other, None).await;

        let started = std::time::Instant::now();
        let report = update_index(&pool, &models, |_, _| {}).await.unwrap();
        println!("RESULT indexed {} meetings, {} passages in {:.1} s", report.reindexed, report.passages, started.elapsed().as_secs_f64());
        assert_eq!(report.reindexed, 2);
        // Unchanged meetings are not re-embedded.
        assert_eq!(update_index(&pool, &models, |_, _| {}).await.unwrap().reindexed, 0);

        for question in ["When will release 4.2 ship and why was it delayed?", "Wo findet das Offsite statt?", "Who is fixing the DKIM records?"] {
            let started = std::time::Instant::now();
            let sources = retrieve(&pool, &models, question, 3).await.unwrap();
            println!("RESULT q={:?} top={:?} ({:.0} ms)", question, sources.iter().map(|s| (&s.meeting_title, s.start_time, (s.score * 100.0).round() / 100.0)).collect::<Vec<_>>(), started.elapsed().as_secs_f64() * 1000.0);
        }
        assert_eq!(retrieve(&pool, &models, "Wo findet das Offsite statt?", 1).await.unwrap()[0].meeting_id, "offsite");
        assert_eq!(retrieve(&pool, &models, "When will release 4.2 ship?", 1).await.unwrap()[0].meeting_id, "sync");

        if let Ok(app_data) = std::env::var("SEARCH_APP_DATA") {
            let model = std::env::var("SEARCH_LLM_MODEL").unwrap_or_else(|_| "qwen3:1.7b-npu".into());
            sqlx::query("INSERT INTO settings (id, provider, model, whisperModel) VALUES ('1', 'builtin-ai', ?, 'large-v3')").bind(&model).execute(&pool).await.unwrap();
            let mut cited = 0;
            for question in [
                "Why was release 4.2 delayed, and who is fixing it?",
                "What is the budget for the support contractor?",
                "Where is the team offsite and who books the flights?",
            ] {
                let started = std::time::Instant::now();
                let (answer, error, sources) = ask(&pool, &PathBuf::from(&app_data), &models, question).await.unwrap();
                let answer = answer.unwrap_or_else(|| panic!("no answer: {:?}", error));
                println!("RESULT answer in {:.1} s, {} sources\nQ: {}\nA: {}\n", started.elapsed().as_secs_f64(), sources.len(), question, answer);
                cited += answer.contains('[') as usize;
            }
            assert!(cited >= 2, "answers should cite sources");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn passages_group_segments_and_mark_speakers() {
        let segs: Vec<(String, Option<f64>, Option<String>)> = (0..30)
            .map(|i| (format!("word{} alpha beta gamma delta epsilon zeta eta", i), Some(i as f64 * 5.0), Some(if i < 10 { "Priya".into() } else { "Marco".into() })))
            .collect();
        let passages = transcript_passages(&segs);
        assert!(passages.len() >= 2);
        assert_eq!(passages[0].start_time, Some(0.0));
        assert!(passages[0].text.starts_with("Priya: word0"));
        assert!(passages.iter().any(|p| p.text.contains("\nMarco: ") || p.text.starts_with("Marco: ")));
    }

    #[test]
    fn summary_split_at_headings() {
        let p = summary_passages("# Summary\nThe release moved to the 21st because of a crash.\n## Action items\n- Marco: fix the crash by Thursday\n");
        assert_eq!(p.len(), 2);
        assert!(p[1].text.contains("Marco: fix the crash"));
    }

    #[test]
    fn prompt_numbers_and_times_sources() {
        let s = Source { number: 1, meeting_id: "m".into(), meeting_title: "Sync".into(), meeting_date: "2026-12-01".into(), kind: "transcript".into(), start_time: Some(125.0), text: "We moved the release.".into(), score: 0.9 };
        let (_, user) = build_prompt("When is the release?", &[s]);
        assert!(user.contains("[1] \"Sync\", 2026-12-01 at 2:05:"));
        assert!(user.contains("Question: When is the release?"));
        assert!(user.contains("in square brackets"));
    }
}
