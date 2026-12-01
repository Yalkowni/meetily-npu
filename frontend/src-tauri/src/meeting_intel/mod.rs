//! Meeting follow-up features:
//! - action items extracted from summaries, with a checklist and a follow-up email;
//! - "Ask your meetings": local semantic search over transcripts and summaries, answered by the
//!   user's summary model with citations.
//!
//! Speaker naming lives in `diarization::voices`; its commands are here because they work on
//! stored meetings.

pub mod action_items;
pub mod commands;
pub mod embedder;
pub mod search;
