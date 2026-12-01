use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use serde::Serialize;
use sqlx::{Row, SqlitePool};
use tauri::{command, AppHandle, Emitter, Manager, Runtime};

use super::{action_items, embedder, search};
use crate::diarization::voices;
use crate::state::AppState;

fn pool<R: Runtime>(app: &AppHandle<R>) -> Result<SqlitePool, String> {
    app.try_state::<AppState>()
        .map(|s| s.db_manager.pool().clone())
        .ok_or_else(|| "Database is not ready yet".to_string())
}

fn app_data_dir<R: Runtime>(app: &AppHandle<R>) -> Result<PathBuf, String> {
    app.path().app_data_dir().map_err(|e| e.to_string())
}

fn models_dir<R: Runtime>(app: &AppHandle<R>) -> Result<PathBuf, String> {
    Ok(app_data_dir(app)?.join("models"))
}

// ---------------------------------------------------------------------------------------------
// Action items
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ActionItem {
    pub id: String,
    pub text: String,
    pub owner: Option<String>,
    pub due: Option<String>,
    pub done: bool,
}

async fn stored_items(pool: &SqlitePool, meeting_id: &str) -> Result<Vec<ActionItem>, String> {
    let rows = sqlx::query("SELECT id, text, owner, due, done FROM action_items WHERE meeting_id = ? ORDER BY position")
        .bind(meeting_id)
        .fetch_all(pool)
        .await
        .map_err(|e| e.to_string())?;
    Ok(rows
        .iter()
        .map(|r| ActionItem {
            id: r.get("id"),
            text: r.get("text"),
            owner: r.get("owner"),
            due: r.get("due"),
            done: r.get::<i64, _>("done") != 0,
        })
        .collect())
}

/// The meeting's action items, re-extracted when the summary changed. Items whose text and
/// owner are unchanged keep their checked state.
#[command]
pub async fn action_items_get<R: Runtime>(app: AppHandle<R>, meeting_id: String) -> Result<Vec<ActionItem>, String> {
    let pool = pool(&app)?;
    let existing = stored_items(&pool, &meeting_id).await?;
    let Some(markdown) = search::meeting_summary_markdown(&pool, &meeting_id).await else {
        return Ok(existing);
    };
    let parsed = action_items::extract(&markdown);
    let unchanged = parsed.len() == existing.len()
        && parsed.iter().zip(&existing).all(|(p, e)| p.text == e.text && p.owner == e.owner && p.due == e.due);
    if unchanged {
        return Ok(existing);
    }
    let mut tx = pool.begin().await.map_err(|e| e.to_string())?;
    sqlx::query("DELETE FROM action_items WHERE meeting_id = ?").bind(&meeting_id).execute(&mut *tx).await.map_err(|e| e.to_string())?;
    for (position, item) in parsed.iter().enumerate() {
        let was_done = existing.iter().any(|e| e.done && e.text == item.text && e.owner == item.owner);
        sqlx::query("INSERT INTO action_items (id, meeting_id, position, text, owner, due, done, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)")
            .bind(uuid::Uuid::new_v4().to_string())
            .bind(&meeting_id)
            .bind(position as i64)
            .bind(&item.text)
            .bind(&item.owner)
            .bind(&item.due)
            .bind((item.done || was_done) as i64)
            .bind(chrono::Utc::now().to_rfc3339())
            .execute(&mut *tx)
            .await
            .map_err(|e| e.to_string())?;
    }
    tx.commit().await.map_err(|e| e.to_string())?;
    stored_items(&pool, &meeting_id).await
}

#[command]
pub async fn action_items_set_done<R: Runtime>(app: AppHandle<R>, id: String, done: bool) -> Result<(), String> {
    sqlx::query("UPDATE action_items SET done = ? WHERE id = ?")
        .bind(done as i64)
        .bind(&id)
        .execute(&pool(&app)?)
        .await
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// A plain-text follow-up email: recap, decisions and action items (with done markers).
#[command]
pub async fn action_items_follow_up_email<R: Runtime>(app: AppHandle<R>, meeting_id: String) -> Result<String, String> {
    let pool = pool(&app)?;
    let (title, created): (String, String) = sqlx::query_as("SELECT title, created_at FROM meetings WHERE id = ?")
        .bind(&meeting_id)
        .fetch_one(&pool)
        .await
        .map_err(|e| e.to_string())?;
    let markdown = search::meeting_summary_markdown(&pool, &meeting_id).await.unwrap_or_default();
    let items: Vec<action_items::ParsedItem> = action_items_get(app.clone(), meeting_id)
        .await?
        .into_iter()
        .map(|i| action_items::ParsedItem { text: i.text, owner: i.owner, due: i.due, done: i.done })
        .collect();
    let date = chrono::DateTime::parse_from_rfc3339(&created)
        .map(|d| d.with_timezone(&chrono::Local).format("%A %-d %B %Y").to_string())
        .unwrap_or_else(|_| created.chars().take(10).collect());
    Ok(action_items::follow_up_email(&title, &date, &markdown, &items))
}

// ---------------------------------------------------------------------------------------------
// Speaker names and the voice library
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct MeetingSpeaker {
    pub label: String,
    pub lines: i64,
    /// A voiceprint for this speaker was saved with the meeting, so the name can be remembered.
    pub has_voiceprint: bool,
}

async fn meeting_folder(pool: &SqlitePool, meeting_id: &str) -> Option<PathBuf> {
    sqlx::query_scalar::<_, Option<String>>("SELECT folder_path FROM meetings WHERE id = ?")
        .bind(meeting_id)
        .fetch_optional(pool)
        .await
        .ok()
        .flatten()
        .flatten()
        .map(PathBuf::from)
}

#[command]
pub async fn speakers_list<R: Runtime>(app: AppHandle<R>, meeting_id: String) -> Result<Vec<MeetingSpeaker>, String> {
    let pool = pool(&app)?;
    let rows = sqlx::query("SELECT speaker, COUNT(*) AS n FROM transcripts WHERE meeting_id = ? AND speaker IS NOT NULL AND speaker <> '' GROUP BY speaker ORDER BY MIN(COALESCE(audio_start_time, 0))")
        .bind(&meeting_id)
        .fetch_all(&pool)
        .await
        .map_err(|e| e.to_string())?;
    let session = match meeting_folder(&pool, &meeting_id).await {
        Some(folder) => voices::load_session(&folder),
        None => Vec::new(),
    };
    Ok(rows
        .iter()
        .map(|r| {
            let label: String = r.get("speaker");
            MeetingSpeaker { has_voiceprint: session.iter().any(|s| s.label == label), label, lines: r.get("n") }
        })
        .collect())
}

/// Rename a speaker throughout a meeting. With `remember`, the speaker's voiceprint from that
/// meeting is added to the voice library so future recordings use the name automatically.
#[command]
pub async fn speakers_rename<R: Runtime>(
    app: AppHandle<R>,
    meeting_id: String,
    from: String,
    to: String,
    remember: bool,
) -> Result<u64, String> {
    let to = to.trim().to_string();
    if to.is_empty() || to.len() > 60 {
        return Err("Enter a name of up to 60 characters".into());
    }
    let pool = pool(&app)?;
    let changed = sqlx::query("UPDATE transcripts SET speaker = ? WHERE meeting_id = ? AND speaker = ?")
        .bind(&to)
        .bind(&meeting_id)
        .bind(&from)
        .execute(&pool)
        .await
        .map_err(|e| e.to_string())?
        .rows_affected();
    if let Some(folder) = meeting_folder(&pool, &meeting_id).await {
        let mut session = voices::load_session(&folder);
        if let Some(speaker) = session.iter_mut().find(|s| s.label == from) {
            if remember {
                voices::learn(&to, &speaker.embedding).map_err(|e| e.to_string())?;
            }
            speaker.label = to.clone();
            let _ = voices::save_session(&folder, &session);
        }
    }
    let _ = app.emit("speakers-changed", &meeting_id);
    Ok(changed)
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SavedVoice {
    pub name: String,
    pub meetings: u32,
}

#[command]
pub async fn voices_list() -> Result<Vec<SavedVoice>, String> {
    Ok(voices::list().into_iter().map(|(name, meetings)| SavedVoice { name, meetings }).collect())
}

#[command]
pub async fn voices_delete(name: String) -> Result<bool, String> {
    voices::remove(&name).map_err(|e| e.to_string())
}

// ---------------------------------------------------------------------------------------------
// Ask your meetings
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SearchStatus {
    pub model_downloaded: bool,
    pub meetings: i64,
    pub indexed_meetings: i64,
    pub passages: i64,
}

#[command]
pub async fn search_status<R: Runtime>(app: AppHandle<R>) -> Result<SearchStatus, String> {
    let pool = pool(&app)?;
    let count = |sql: &'static str| {
        let pool = pool.clone();
        async move { sqlx::query_scalar::<_, i64>(sql).fetch_one(&pool).await.unwrap_or(0) }
    };
    Ok(SearchStatus {
        model_downloaded: embedder::is_downloaded(&models_dir(&app)?),
        meetings: count("SELECT COUNT(*) FROM meetings").await,
        indexed_meetings: count("SELECT COUNT(*) FROM search_index_state").await,
        passages: count("SELECT COUNT(*) FROM search_chunks").await,
    })
}

static INDEXING: AtomicBool = AtomicBool::new(false);

/// Download the embedding model if needed, then index new or changed meetings.
/// Progress: `search-model-download-progress` {downloaded,total}, `search-index-progress` {done,total}.
#[command]
pub async fn search_prepare<R: Runtime>(app: AppHandle<R>) -> Result<search::IndexReport, String> {
    if INDEXING.swap(true, Ordering::SeqCst) {
        return Err("Indexing is already running".into());
    }
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            INDEXING.store(false, Ordering::SeqCst);
        }
    }
    let _reset = Reset;
    let models = models_dir(&app)?;
    let download_app = app.clone();
    embedder::ensure_downloaded(&models, move |downloaded, total| {
        let _ = download_app.emit("search-model-download-progress", serde_json::json!({ "downloaded": downloaded, "total": total }));
    })
    .await
    .map_err(|e| format!("Downloading the search model failed: {}", e))?;
    let progress_app = app.clone();
    search::update_index(&pool(&app)?, &models, move |done, total| {
        let _ = progress_app.emit("search-index-progress", serde_json::json!({ "done": done, "total": total }));
    })
    .await
    .map_err(|e| format!("Indexing failed: {:#}", e))
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct AskResult {
    pub answer: Option<String>,
    /// Why there is no answer (no model configured, provider error, nothing indexed).
    pub error: Option<String>,
    pub sources: Vec<search::Source>,
}

#[command]
pub async fn search_ask<R: Runtime>(app: AppHandle<R>, question: String) -> Result<AskResult, String> {
    let question = question.trim().to_string();
    if question.is_empty() {
        return Err("Type a question".into());
    }
    // Bring the index up to date first (cheap when nothing changed).
    if !INDEXING.load(Ordering::SeqCst) {
        search_prepare(app.clone()).await?;
    }
    let (answer, error, sources) = search::ask(&pool(&app)?, &app_data_dir(&app)?, &models_dir(&app)?, &question)
        .await
        .map_err(|e| format!("{:#}", e))?;
    Ok(AskResult { answer, error, sources })
}
